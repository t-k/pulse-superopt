// PulseSuperoptPass: Fail-closed LLVM 22 New Pass Manager PassPlugin for
// transparently applying F* LRAT-verified replacements from a pinned manifest.
//
// Soundness / TCB contract:
// - NEVER synthesizes or proves optimizations inside the compiler.
// - NEVER falls back to name+type matching.
// - Requires exact SHA-256 match of BOTH:
//     (1) The serialized LLVM IR of the target LHS function at the exact
//         PipelineEarlySimplification hook point (`lhs_ir_sha256`).
//     (2) The raw bytes of the RHS `.ll` buffer read ONCE into memory
//         (`rhs_ir_sha256`), preventing TOCTOU swaps between check and parse.
// - Requires exact match of target triple, DataLayout, calling convention,
//   and FunctionType, and rejects `sret`/`byval` ABI attributes.
// - On any mismatch or I/O error, leaves the module untouched (fail-safe).

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#if __has_include("llvm/Plugins/PassPlugin.h")
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <cstdlib>
#include <string>
#include <vector>

using namespace llvm;

namespace {

struct ManifestEntry {
  std::string fn_name;
  std::string lhs_ir_sha256;
  std::string rhs_ll_path;
  std::string rhs_fn_name;
  std::string rhs_ir_sha256;
  std::string target_triple;
  std::string data_layout;
  unsigned calling_conv = 0;
};

static std::string sha256Hex(StringRef data) {
  auto digest = SHA256::hash(ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(data.data()), data.size()));
  return toHex(digest, /*LowerCase=*/true);
}

static std::string serializeFunctionIR(const Function &F) {
  std::string out;
  raw_string_ostream os(out);
  F.print(os);
  os.flush();
  return out;
}

static bool hasUnsupportedAbiAttrs(const Function &F) {
  auto checkAttrs = [](const AttributeSet &AS) {
    return AS.hasAttribute(Attribute::StructRet) ||
           AS.hasAttribute(Attribute::ByVal) ||
           AS.hasAttribute(Attribute::InReg) ||
           AS.hasAttribute(Attribute::InAlloca) ||
           AS.hasAttribute(Attribute::Preallocated) ||
           AS.hasAttribute(Attribute::SwiftSelf) ||
           AS.hasAttribute(Attribute::SwiftError);
  };
  if (checkAttrs(F.getAttributes().getRetAttrs()))
    return true;
  for (unsigned i = 0; i < F.arg_size(); ++i) {
    if (checkAttrs(F.getAttributes().getParamAttrs(i)))
      return true;
  }
  return false;
}

static bool abiSignZeroExtMatch(const Function &A, const Function &B) {
  auto sameExt = [](const AttributeSet &X, const AttributeSet &Y) {
    return X.hasAttribute(Attribute::SExt) == Y.hasAttribute(Attribute::SExt) &&
           X.hasAttribute(Attribute::ZExt) == Y.hasAttribute(Attribute::ZExt);
  };
  if (!sameExt(A.getAttributes().getRetAttrs(), B.getAttributes().getRetAttrs()))
    return false;
  if (A.arg_size() != B.arg_size())
    return false;
  for (unsigned i = 0; i < A.arg_size(); ++i) {
    if (!sameExt(A.getAttributes().getParamAttrs(i),
                 B.getAttributes().getParamAttrs(i)))
      return false;
  }
  return true;
}

static bool valueHasForbiddenGlobalRef(const Value *V, const Function &Self) {
  if (const auto *GV = dyn_cast<GlobalValue>(V)) {
    if (GV == &Self)
      return true; // Reject direct recursion
    if (const auto *Fn = dyn_cast<Function>(GV)) {
      return !Fn->isIntrinsic();
    }
    // Reject any GlobalVariable, GlobalAlias, GlobalIFunc reference so F.print()
    // SHA-256 is 100% self-contained with zero hidden external state.
    return true;
  }
  if (const auto *C = dyn_cast<Constant>(V)) {
    for (const Use &U : C->operands()) {
      if (valueHasForbiddenGlobalRef(U.get(), Self))
        return true;
    }
  }
  return false;
}

static bool hasExternalDependency(const Function &F) {
  for (const Instruction &I : instructions(F)) {
    for (const Use &U : I.operands()) {
      if (valueHasForbiddenGlobalRef(U.get(), F))
        return true;
    }
  }
  return false;
}

static bool loadManifest(StringRef path, std::vector<ManifestEntry> &entries) {
  auto bufOrErr = MemoryBuffer::getFile(path);
  if (!bufOrErr) {
    errs() << "[pulse-superopt-pass] cannot open manifest: " << path << "\n";
    return false;
  }
  auto parsed = json::parse(bufOrErr.get()->getBuffer());
  if (!parsed) {
    errs() << "[pulse-superopt-pass] invalid manifest JSON: "
           << toString(parsed.takeError()) << "\n";
    return false;
  }
  const auto *root = parsed->getAsObject();
  if (!root)
    return false;
  const auto *arr = root->getArray("entries");
  if (!arr)
    return false;

  for (const auto &item : *arr) {
    const auto *obj = item.getAsObject();
    if (!obj)
      continue;
    auto fn = obj->getString("fn_name");
    auto lhs_sha = obj->getString("lhs_ir_sha256");
    auto rhs_path = obj->getString("rhs_ll_path");
    auto rhs_fn = obj->getString("rhs_fn_name");
    auto rhs_sha = obj->getString("rhs_ir_sha256");
    auto triple = obj->getString("target_triple");
    auto dl = obj->getString("data_layout");
    auto cc = obj->getInteger("calling_conv");
    if (!fn || !lhs_sha || !rhs_path || !rhs_fn || !rhs_sha || !triple || !dl ||
        !cc) {
      errs() << "[pulse-superopt-pass] skipping incomplete manifest entry\n";
      continue;
    }
    if (lhs_sha->size() != 64 || rhs_sha->size() != 64) {
      errs() << "[pulse-superopt-pass] skipping entry with invalid SHA-256\n";
      continue;
    }
    ManifestEntry e;
    e.fn_name = fn->str();
    e.lhs_ir_sha256 = lhs_sha->lower();
    e.rhs_ll_path = rhs_path->str();
    e.rhs_fn_name = rhs_fn->str();
    e.rhs_ir_sha256 = rhs_sha->lower();
    e.target_triple = triple->str();
    e.data_layout = dl->str();
    e.calling_conv = static_cast<unsigned>(*cc);
    entries.push_back(std::move(e));
  }
  return true;
}

static bool replaceFunctionBodyVerified(Module &M, Function &TargetF,
                                        const ManifestEntry &E) {
  if (TargetF.isDeclaration() || hasUnsupportedAbiAttrs(TargetF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": declaration or unsupported ABI attributes\n";
    return false;
  }
  if (hasExternalDependency(TargetF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": LHS references external global or non-intrinsic function\n";
    return false;
  }
  if (M.getTargetTriple().str() != E.target_triple) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": target_triple mismatch\n";
    return false;
  }
  if (M.getDataLayoutStr() != E.data_layout) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": data_layout mismatch\n";
    return false;
  }
  if (TargetF.getCallingConv() != E.calling_conv) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": calling_conv mismatch\n";
    return false;
  }

  // 1. Exact LHS IR SHA-256 check (no name+type fallback!)
  std::string lhsText = serializeFunctionIR(TargetF);
  std::string actualLhsSha = sha256Hex(lhsText);
  if (actualLhsSha != E.lhs_ir_sha256) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": lhs_ir_sha256 mismatch (got " << actualLhsSha << ")\n";
    return false;
  }

  // 2. Read RHS into an owned, non-mmap byte buffer (IsVolatile=true + std::string copy)
  // before hashing and parsing to eliminate mmap TOCTOU races completely.
  auto rhsBufOrErr = MemoryBuffer::getFile(
      E.rhs_ll_path, /*IsText=*/false, /*RequiresNullTerminator=*/false,
      /*IsVolatile=*/true);
  if (!rhsBufOrErr) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": cannot read rhs_ll_path\n";
    return false;
  }
  std::string ownedRhsBytes(rhsBufOrErr.get()->getBufferStart(),
                            rhsBufOrErr.get()->getBufferSize());
  std::string actualRhsSha = sha256Hex(ownedRhsBytes);
  if (actualRhsSha != E.rhs_ir_sha256) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": rhs_ir_sha256 mismatch (got " << actualRhsSha << ")\n";
    return false;
  }

  // 3. Parse the owned hashed bytes into a temporary Module in the SAME LLVMContext.
  // Clang -O3 enables discardValueNames on its LLVMContext, which rejects textual `.ll`
  // unless temporarily disabled during parseIR.
  SMDiagnostic Err;
  LLVMContext &Ctx = M.getContext();
  const bool prevDiscard = Ctx.shouldDiscardValueNames();
  Ctx.setDiscardValueNames(false);
  std::unique_ptr<Module> RhsMod =
      parseIR(MemoryBufferRef(ownedRhsBytes, "pulse_opt_rhs.ll"), Err, Ctx);
  Ctx.setDiscardValueNames(prevDiscard);
  if (!RhsMod) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": failed to parse RHS IR: ";
    Err.print("pulse-superopt-pass", errs());
    return false;
  }
  if (RhsMod->getTargetTriple().str() != E.target_triple ||
      RhsMod->getDataLayoutStr() != E.data_layout) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS module target_triple/data_layout mismatch\n";
    return false;
  }
  Function *RhsF = RhsMod->getFunction(E.rhs_fn_name);
  if (!RhsF || RhsF->isDeclaration() || hasUnsupportedAbiAttrs(*RhsF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS function missing or invalid\n";
    return false;
  }
  if (hasExternalDependency(*RhsF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS references external global or non-intrinsic function\n";
    return false;
  }
  if (RhsF->getFunctionType() != TargetF.getFunctionType() ||
      RhsF->getCallingConv() != TargetF.getCallingConv() ||
      !abiSignZeroExtMatch(TargetF, *RhsF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS FunctionType/CallingConv/ABI ext attribute mismatch\n";
    return false;
  }
  if (verifyFunction(*RhsF, &errs())) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS function failed pre-clone IR verification\n";
    return false;
  }

  // 4. Stage clone into an ISOLATED temporary Module BEFORE touching M at all,
  // so M (including its intrinsic declarations) remains 100% untouched on failure.
  auto StageMod = std::make_unique<Module>("pulse_opt_stage", Ctx);
  StageMod->setTargetTriple(M.getTargetTriple());
  StageMod->setDataLayout(M.getDataLayout());
  Function *StagedF = Function::Create(
      TargetF.getFunctionType(), GlobalValue::ExternalLinkage,
      TargetF.getName(), StageMod.get());
  StagedF->setCallingConv(TargetF.getCallingConv());

  ValueToValueMapTy StageMap;
  for (Instruction &I : instructions(*RhsF)) {
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      Function *Callee = CB->getCalledFunction();
      if (!Callee || !Callee->isIntrinsic())
        return false;
      StageMap[Callee] = StageMod->getOrInsertFunction(
          Callee->getName(), Callee->getFunctionType()).getCallee();
    }
  }
  auto RhsArgIt = RhsF->arg_begin();
  for (Argument &SArg : StagedF->args()) {
    StageMap[&*RhsArgIt] = &SArg;
    ++RhsArgIt;
  }

  SmallVector<ReturnInst *, 8> StageReturns;
  CloneFunctionInto(StagedF, RhsF, StageMap,
                    CloneFunctionChangeType::DifferentModule, StageReturns);
  if (verifyFunction(*StagedF, &errs())) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": staged clone failed IR verification (module untouched)\n";
    return false;
  }

  // 5. Commit verified staged body into TargetF (only now touch M).
  ValueToValueMapTy CommitMap;
  for (Instruction &I : instructions(*StagedF)) {
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      Function *Callee = CB->getCalledFunction();
      if (Callee && Callee->isIntrinsic()) {
        CommitMap[Callee] = M.getOrInsertFunction(
            Callee->getName(), Callee->getFunctionType()).getCallee();
      }
    }
  }
  auto SArgIt = StagedF->arg_begin();
  for (Argument &TArg : TargetF.args()) {
    CommitMap[&*SArgIt] = &TArg;
    ++SArgIt;
  }
  TargetF.deleteBody();
  SmallVector<ReturnInst *, 8> CommitReturns;
  CloneFunctionInto(&TargetF, StagedF, CommitMap,
                    CloneFunctionChangeType::DifferentModule, CommitReturns);

  errs() << "[pulse-superopt-pass] APPLIED verified replacement for "
         << E.fn_name << " (lhs=" << actualLhsSha.substr(0, 12)
         << " rhs=" << actualRhsSha.substr(0, 12) << ")\n";
  return true;
}

class PulseSuperoptPass : public PassInfoMixin<PulseSuperoptPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    // Optional helper mode to emit exact early-pipeline LHS IR hash for manifest creation
    if (const char *dumpFn = std::getenv("PULSE_OPT_DUMP_LHS_HASH")) {
      StringRef target(dumpFn);
      for (Function &F : M) {
        if (F.isDeclaration())
          continue;
        if (target == "*" || F.getName() == target) {
          std::string ir = serializeFunctionIR(F);
          json::Object info;
          info["fn_name"] = F.getName().str();
          info["lhs_ir_sha256"] = sha256Hex(ir);
          info["target_triple"] = M.getTargetTriple().str();
          info["data_layout"] = M.getDataLayoutStr();
          info["calling_conv"] = static_cast<int64_t>(F.getCallingConv());
          errs() << "PULSE_OPT_LHS_META " << json::Value(std::move(info))
                 << "\n";
        }
      }
    }

    const char *manifestPath = std::getenv("PULSE_OPT_MANIFEST");
    if (!manifestPath || manifestPath[0] == '\0')
      return PreservedAnalyses::all();

    std::vector<ManifestEntry> entries;
    if (!loadManifest(manifestPath, entries) || entries.empty())
      return PreservedAnalyses::all();

    bool changed = false;
    for (const auto &E : entries) {
      if (Function *F = M.getFunction(E.fn_name)) {
        if (replaceFunctionBodyVerified(M, *F, E))
          changed = true;
      }
    }
    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
      LLVM_PLUGIN_API_VERSION,
      "PulseSuperoptPass",
      "2.0.0",
      [](PassBuilder &PB) {
        // Hook BEFORE inlining so replacements propagate into all callers
        // (normal, always_inline, and noinline functions alike).
        PB.registerPipelineEarlySimplificationEPCallback(
            [](ModulePassManager &MPM, OptimizationLevel, ThinOrFullLTOPhase) {
              MPM.addPass(PulseSuperoptPass());
            });
        PB.registerPipelineParsingCallback(
            [](StringRef Name, ModulePassManager &MPM,
               ArrayRef<PassBuilder::PipelineElement>) {
              if (Name == "pulse-superopt") {
                MPM.addPass(PulseSuperoptPass());
                return true;
              }
              return false;
            });
      },
  };
}
