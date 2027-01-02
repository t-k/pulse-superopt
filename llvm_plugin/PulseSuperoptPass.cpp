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

#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/IR/CFG.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#if __has_include("llvm/Plugins/PassPlugin.h")
#include "llvm/Plugins/PassPlugin.h"
#else
#include "llvm/Passes/PassPlugin.h"
#endif
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <cstdlib>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

using namespace llvm;

namespace {

struct ManifestEntry {
  std::string site;
  bool fused = false;
  std::string fn_name;
  std::string lhs_ir_sha256;
  std::string rhs_ll_path;
  std::string bundle_dir;
  std::string bundle_digest;
  std::string rhs_fn_name;
  std::string rhs_ir_sha256;
  std::string lhs_bytes, lhs_fn_name;
  std::string rhs_bytes;
  std::string target_triple;
  std::string data_layout;
  unsigned calling_conv = 0;
  std::string footprint;
  int64_t window_bytes = 0;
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

  // Function::print references identified structs without their layouts.
  SmallVector<Type *> types{F.getFunctionType()};
  auto serializeAttributes = [&](AttributeList attrs) {
    // AttributeList prints the indexed sets inline, independent of group IDs.
    attrs.print(os);
    os << "\n";
    for (AttributeSet set : attrs)
      for (Attribute attr : set)
        if (attr.isTypeAttribute())
          types.push_back(attr.getValueAsType());
  };
  serializeAttributes(F.getAttributes());

  SmallVector<const MDNode *> metadata;
  auto addAttachments = [&](const auto &value) {
    SmallVector<std::pair<unsigned, MDNode *>> attachments;
    value.getAllMetadata(attachments);
    for (auto [kind, node] : attachments)
      if (kind != LLVMContext::MD_dbg && kind != LLVMContext::MD_prof &&
          kind != F.getContext().getMDKindID("srcloc"))
        metadata.push_back(node);
  };
  addAttachments(F);
  SmallVector<const Value *> operands;
  for (const Instruction &I : instructions(F)) {
    types.push_back(I.getType());
    if (auto *AI = dyn_cast<AllocaInst>(&I))
      types.push_back(AI->getAllocatedType());
    addAttachments(I);
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      types.push_back(CB->getFunctionType());
      serializeAttributes(CB->getAttributes());
      if (auto *Callee = CB->getCalledFunction(); Callee && Callee->isIntrinsic())
        serializeAttributes(Callee->getAttributes());
    }
    if (auto *GEP = dyn_cast<GetElementPtrInst>(&I))
      types.push_back(GEP->getSourceElementType());
    for (const Use &U : I.operands()) {
      operands.push_back(U.get());
      if (auto *value = dyn_cast<MetadataAsValue>(U.get())) {
        if (auto *node = dyn_cast<MDNode>(value->getMetadata()))
          metadata.push_back(node);
        else if (auto *wrapped = dyn_cast<ValueAsMetadata>(value->getMetadata()))
          operands.push_back(wrapped->getValue());
      }
    }
  }
  if (!metadata.empty()) {
    ModuleSlotTracker slots(F.getParent());
    slots.incorporateFunction(F);
    SmallPtrSet<const MDNode *, 32> seen;
    while (!metadata.empty()) {
      const MDNode *node = metadata.pop_back_val();
      if (!seen.insert(node).second)
        continue;
      node->print(os, slots, F.getParent());
      os << '\n';
      for (const MDOperand &operand : node->operands())
        if (auto *child = dyn_cast_or_null<MDNode>(operand.get()))
          metadata.push_back(child);
        else if (auto *wrapped = dyn_cast_or_null<ValueAsMetadata>(operand.get()))
          operands.push_back(wrapped->getValue());
    }
  }
  SmallPtrSet<const Value *, 32> seenValues;
  while (!operands.empty()) {
    const Value *V = operands.pop_back_val();
    if (!seenValues.insert(V).second)
      continue;
    types.push_back(V->getType());
    if (auto *C = dyn_cast<Constant>(V); C && !isa<GlobalValue>(C)) {
      if (auto *GEP = dyn_cast<GEPOperator>(C))
        types.push_back(GEP->getSourceElementType());
      for (const Use &U : C->operands())
        operands.push_back(U.get());
    }
  }

  SmallPtrSet<Type *, 32> seenTypes;
  bool needsModuleSlots = false;
  std::set<std::string> definitions;
  while (!types.empty()) {
    Type *T = types.pop_back_val();
    if (!seenTypes.insert(T).second)
      continue;
    if (auto *ST = dyn_cast<StructType>(T); ST && !ST->isLiteral()) {
      needsModuleSlots |= ST->getName().empty();
      std::string definition;
      raw_string_ostream stream(definition);
      ST->print(stream);
      definitions.insert(definition);
    }
    for (Type *child : T->subtypes())
      types.push_back(child);
  }
  if (needsModuleSlots) {
    // Standalone Type::print can use pointer addresses for unnamed types.
    // Module printing assigns the same stable slots as the function printer.
    std::string moduleText;
    raw_string_ostream stream(moduleText);
    F.getParent()->print(stream, nullptr);
    definitions.clear();
    StringRef rest(moduleText);
    while (!rest.empty()) {
      auto [line, tail] = rest.split('\n');
      if (line.starts_with("%") && line.contains(" = type "))
        definitions.insert(line.str());
      rest = tail;
    }
  }
  for (const auto &definition : definitions)
    os << definition << '\n';
  os.flush();
  return out;
}

static bool hasUnsupportedAbiAttrs(const Function &F) {
  if (F.hasPrefixData() || F.hasPrologueData() || F.hasPersonalityFn())
    return true;
  SmallVector<std::pair<unsigned, MDNode *>, 4> MDs;
  F.getAllMetadata(MDs);
  for (const auto &MD : MDs)
    if (MD.first != LLVMContext::MD_dbg && MD.first != LLVMContext::MD_prof)
      return true;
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

static bool hasContextIntrinsic(const Function &F) {
  for (const Instruction &I : instructions(F)) {
    const auto *Call = dyn_cast<CallBase>(&I);
    if (!Call)
      continue;
    const auto *Fn = dyn_cast<Function>(Call->getCalledOperand()->stripPointerCasts());
    if (!Fn)
      continue;
    StringRef Name = Fn->getName();
    for (StringRef Prefix : {"llvm.vscale", "llvm.objectsize", "llvm.is.constant", "llvm.returnaddress",
                             "llvm.frameaddress", "llvm.stacksave", "llvm.stackrestore",
                             "llvm.eh.", "llvm.addressofreturnaddress", "llvm.localescape",
                             "llvm.localrecover", "llvm.preserve.", "llvm.bpf.",
                             "llvm.type.", "llvm.public.type."})
      if (Name.starts_with(Prefix))
        return true;
  }
  return false;
}

static bool hasExternalDependency(const Function &F) {
  if (hasContextIntrinsic(F))
    return true;
  SmallVector<const Metadata *> pending;
  auto addAttachments = [&](const auto &value) {
    SmallVector<std::pair<unsigned, MDNode *>> attachments;
    value.getAllMetadata(attachments);
    for (const auto &attachment : attachments)
      pending.push_back(attachment.second);
  };
  addAttachments(F);
  for (const Instruction &I : instructions(F)) {
    addAttachments(I);
    if (const auto *Call = dyn_cast<CallBase>(&I))
      if (!Call->getCalledFunction() || !Call->getCalledFunction()->isIntrinsic())
        return true;
    for (const Use &U : I.operands()) {
      if (auto *M = dyn_cast<MetadataAsValue>(U.get()))
        pending.push_back(M->getMetadata());
      if (valueHasForbiddenGlobalRef(U.get(), F))
        return true;
    }
  }
  SmallPtrSet<const Metadata *, 32> seen;
  while (!pending.empty()) {
    const Metadata *M = pending.pop_back_val();
    if (!M || !seen.insert(M).second)
      continue;
    if (auto *wrapped = dyn_cast<ValueAsMetadata>(M)) {
      if (wrapped->getValue() != &F && valueHasForbiddenGlobalRef(wrapped->getValue(), F))
        return true;
    } else if (auto *node = dyn_cast<MDNode>(M)) {
      for (const MDOperand &operand : node->operands())
        pending.push_back(operand.get());
    }
  }
  return false;
}

static SmallVector<StringRef, 32> targetFeatures(const Function &F) {
  SmallVector<StringRef, 32> parts;
  if (F.hasFnAttribute("target-features"))
    F.getFnAttribute("target-features").getValueAsString().split(parts, ',', -1, false);
  for (StringRef &part : parts)
    part = part.trim();
  return parts;
}

static bool isPortableIntrinsic(StringRef name) {
  static constexpr const char *kPortable[] = {
      "abs", "smin", "smax", "umin", "umax", "ctpop", "ctlz", "cttz", "bswap", "bitreverse",
      "fshl", "fshr", "sadd.sat", "uadd.sat", "ssub.sat", "usub.sat", "sshl.sat", "ushl.sat",
      "sadd.with.overflow", "uadd.with.overflow", "ssub.with.overflow", "usub.with.overflow",
      "smul.with.overflow", "umul.with.overflow",
      "vector.reduce.add", "vector.reduce.mul", "vector.reduce.and", "vector.reduce.or", "vector.reduce.xor",
      "vector.reduce.smin", "vector.reduce.smax", "vector.reduce.umin", "vector.reduce.umax",
      "vector.reduce.fadd", "vector.reduce.fmul", "vector.reduce.fmin", "vector.reduce.fmax",
      "vector.reduce.fminimum", "vector.reduce.fmaximum", "vector.reverse", "vector.splice",
      "masked.load", "masked.store", "masked.gather", "masked.scatter", "masked.expandload",
      "masked.compressstore",
      "fabs", "sqrt", "fma", "fmuladd", "copysign", "minnum", "maxnum", "minimum", "maximum", "is.fpclass",
      "ceil", "floor", "trunc", "round", "roundeven", "rint", "nearbyint", "canonicalize",
      "sin", "cos", "exp", "exp2", "log", "log2", "log10", "pow", "powi",
      "lifetime.start", "lifetime.end", "assume", "expect", "expect.with.probability",
      "dbg.declare", "dbg.value", "dbg.assign", "dbg.label", "memcpy", "memmove", "memset",
      "memcpy.inline", "memset.inline",
  };
  for (const char *item : kPortable)
    if (name == item)
      return true;
  return false;
}

static StringRef lookupFeature(StringRef key, std::initializer_list<std::pair<const char *, const char *>> table) {
  for (const auto &[op, feat] : table)
    if (key == op)
      return feat;
  return "";
}

static bool rhsFeaturesSubsetOfLhs(const Function &LhsF, const Function &RhsF) {
  auto lhs = targetFeatures(LhsF);
  auto rhs = targetFeatures(RhsF);
  const auto &triple = LhsF.getParent()->getTargetTriple();
  auto enabled = [&](StringRef feature) {
    auto disabled = [&](StringRef key) { return llvm::is_contained(lhs, ("-" + key).str()); };
    if (feature.empty() || !llvm::is_contained(lhs, ("+" + feature).str()) || disabled(feature))
      return false;
    if (!triple.isX86())
      return true;
    if (feature.starts_with("avx512") && (disabled("fma") || disabled("f16c")))
      return false;
    if ((feature == "avx512vbmi" || feature == "avx512bitalg") && disabled("avx512bw"))
      return false;
    // Reject conflicting prerequisite disables even when both functions use identical flags.
    for (StringRef key : {"sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "avx", "avx2", "avx512f"}) {
      if (key == feature)
        break;
      if (disabled(key))
        return false;
    }
    return true;
  };
  for (const Instruction &I : instructions(RhsF)) {
    const auto *call = dyn_cast<CallBase>(&I);
    if (!call)
      continue;
    const auto *fn = dyn_cast<Function>(call->getCalledOperand()->stripPointerCasts());
    if (!fn || !fn->getIntrinsicID())
      return false;
    StringRef name = Intrinsic::getBaseName(fn->getIntrinsicID());
    if (isPortableIntrinsic(name.drop_front(StringRef("llvm.").size())))
      continue;
    if (!name.starts_with("llvm.x86.") && !name.starts_with("llvm.aarch64."))
      return false;
    if (name.starts_with("llvm.x86.") ? !triple.isX86() : !triple.isAArch64())
      return false;
    if (name.starts_with("llvm.x86.avx512.")) {
      auto [op, width] = name.drop_front(StringRef("llvm.x86.avx512.").size()).rsplit('.');
      if (!enabled("avx512f") || (width != "512" &&
          ((width != "128" && width != "256") || !enabled("avx512vl"))))
        return false;
      StringRef feature = lookupFeature(op, {
          {"vpdpbusd", "avx512vnni"}, {"vpdpbusds", "avx512vnni"},
          {"vpdpwssd", "avx512vnni"}, {"vpdpwssds", "avx512vnni"},
          {"vpopcnt", "avx512vpopcntdq"}, {"vpopcnt.d", "avx512vpopcntdq"},
          {"vpopcnt.q", "avx512vpopcntdq"}, {"vpopcntd", "avx512vpopcntdq"},
          {"vpopcntq", "avx512vpopcntdq"},
          {"vpopcnt.b", "avx512bitalg"}, {"vpopcnt.w", "avx512bitalg"},
          {"vpopcntb", "avx512bitalg"}, {"vpopcntw", "avx512bitalg"},
          {"pshufbitqmb", "avx512bitalg"}, {"vpshufbitqmb", "avx512bitalg"},
          {"vbmi", "avx512vbmi"}, {"permi2var.qi", "avx512vbmi"},
          {"vpermi2var.qi", "avx512vbmi"}, {"vpermvar.qi", "avx512vbmi"},
          {"permvar.qi", "avx512vbmi"},
          {"mask.cmp.b", "avx512bw"}, {"mask.pcmpeq.b", "avx512bw"},
          {"mask.pcmpgt.b", "avx512bw"}, {"mask.pshuf.b", "avx512bw"},
          {"mask.ptestm.b", "avx512bw"}, {"mask.ptestn.b", "avx512bw"},
          {"bw", "avx512bw"}, {"permvar.hi", "avx512bw"}, {"vpermi2var.hi", "avx512bw"},
          {"pternlog.d", "avx512f"}, {"pternlog.q", "avx512f"},
          {"permvar.di", "avx512f"}, {"permvar.si", "avx512f"},
          {"vpermi2var.d", "avx512f"}, {"vpermi2var.q", "avx512f"},
          {"vpermi2var.ps", "avx512f"}, {"vpermi2var.pd", "avx512f"},
          {"pmull.q", "avx512dq"},
      });
      if (feature.empty() || !enabled(feature))
        return false;
      continue;
    }
    StringRef required = StringSwitch<StringRef>(name)
        .StartsWith("llvm.x86.sse42.", "sse4.2")
        .StartsWith("llvm.x86.sse41.", "sse4.1")
        .StartsWith("llvm.x86.ssse3.", "ssse3")
        .StartsWith("llvm.x86.avx2.", "avx2")
        .StartsWith("llvm.x86.avx.", "avx")
        .StartsWith("llvm.aarch64.crc32", "crc")
        .Default("");
    if (name.consume_front("llvm.aarch64.neon.")) {
      if (!enabled("neon") || llvm::is_contained(lhs, "-fp-armv8"))
        return false;
      required = lookupFeature(name, {
          {"smmla", "i8mm"}, {"ummla", "i8mm"}, {"usmmla", "i8mm"}, {"usdot", "i8mm"}, {"sudot", "i8mm"},
          {"bfdot", "bf16"}, {"bfmmla", "bf16"}, {"bfmlalb", "bf16"}, {"bfmlalt", "bf16"},
          {"sdot", "dotprod"}, {"udot", "dotprod"},
          {"pmull64", "aes"},
          {"sha3", "sha3"}, {"eor3", "sha3"}, {"rax1", "sha3"}, {"xar", "sha3"}, {"bcax", "sha3"},
          {"uaddv", "neon"}, {"saddv", "neon"}, {"uaddlv", "neon"}, {"saddlv", "neon"},
          {"umaxv", "neon"}, {"uminv", "neon"}, {"smaxv", "neon"}, {"sminv", "neon"},
          {"tbl1", "neon"}, {"tbl2", "neon"}, {"tbl3", "neon"}, {"tbl4", "neon"},
          {"tbx1", "neon"}, {"tbx2", "neon"}, {"tbx3", "neon"}, {"tbx4", "neon"},
          {"uaddlp", "neon"}, {"saddlp", "neon"}, {"umull", "neon"}, {"smull", "neon"},
          {"pmull", "neon"}, {"rbit", "neon"}, {"cls", "neon"}, {"cnt", "neon"},
      });
    }
    if (!enabled(required))
      return false;
  }
  // Feature implications make disables order-sensitive, even across different keys.
  auto disabled = [](StringRef part) { return part.starts_with("-"); };
  if (llvm::any_of(lhs, disabled) || llvm::any_of(rhs, disabled))
    return lhs == rhs && LhsF.getFnAttribute("target-cpu") == RhsF.getFnAttribute("target-cpu");
  StringRef cpu = RhsF.hasFnAttribute("target-cpu") ? RhsF.getFnAttribute("target-cpu").getValueAsString() : StringRef();
  if (!cpu.empty() && cpu != "generic" &&
      (!LhsF.hasFnAttribute("target-cpu") || cpu != LhsF.getFnAttribute("target-cpu").getValueAsString()))
    return false;
  return llvm::all_of(rhs, [&](StringRef part) { return llvm::is_contained(lhs, part); });
}

static bool requiresStrongerArgs(AttributeSet target, AttributeSet candidate, uint64_t window = 0) {
  for (auto K : {Attribute::NonNull, Attribute::NoUndef, Attribute::NoAlias})
    if (candidate.hasAttribute(K) && !target.hasAttribute(K))
      return true;
  return candidate.getAlignment().valueOrOne() > target.getAlignment().valueOrOne() ||
         candidate.getDereferenceableBytes() > std::max(window, target.getDereferenceableBytes()) ||
         candidate.getDereferenceableOrNullBytes() >
             std::max({window, target.getDereferenceableBytes(), target.getDereferenceableOrNullBytes()}) ||
         (candidate.hasAttribute(Attribute::NoFPClass) &&
          (!target.hasAttribute(Attribute::NoFPClass) ||
           (candidate.getNoFPClass() & target.getNoFPClass()) != candidate.getNoFPClass())) ||
         (candidate.hasAttribute(Attribute::Range) &&
          candidate.getAttribute(Attribute::Range) != target.getAttribute(Attribute::Range));
}

static bool matchesBundle(ManifestEntry &E) {
  // Parse only the same owned bytes that passed both hash checks.
  auto rhs = MemoryBuffer::getFileAsStream(E.rhs_ll_path);
  if (!rhs)
    return false;
  E.rhs_bytes = (*rhs)->getBuffer().str();
  if (sha256Hex(E.rhs_bytes) != E.rhs_ir_sha256) {
    errs() << "[pulse-superopt-pass] rhs_ir_sha256 mismatch for " << E.fn_name << "\n";
    return false;
  }
  auto file = MemoryBuffer::getFileAsStream(E.bundle_dir + "/manifest.json");
  auto lhs = MemoryBuffer::getFileAsStream(E.bundle_dir + "/a.ll");
  if (!file || !lhs)
    return false;
  std::string bytes = (*file)->getBuffer().str();
  E.lhs_bytes = (*lhs)->getBuffer().str();
  const auto lhsHash = sha256Hex(E.lhs_bytes);
  std::string binding;
  if (!E.site.empty())
    binding = "|callsite=" + E.site + "|fused=" + (E.fused ? "1" : "0");
  if (sha256Hex("m=" + sha256Hex(bytes) + "|a=" + lhsHash +
                "|b=" + sha256Hex(E.rhs_bytes) + "|lhs=" + E.lhs_ir_sha256 +
                "|fn=" + E.fn_name + binding) != E.bundle_digest)
    return false;
  auto parsed = json::parse(bytes);
  if (!parsed) {
    consumeError(parsed.takeError());
    return false;
  }
  auto *obj = parsed->getAsObject();
  if (!obj || obj->getString("schema") != StringRef("pequiv-bundle-v1") ||
      (obj->get("out_param") && !obj->getNull("out_param")) ||
      (obj->get("use_site") && obj->getString("use_site") != StringRef("none")) ||
      obj->getString("fn_b") != StringRef(E.rhs_fn_name) ||
      obj->getString("footprint") != StringRef(E.footprint))
    return false;
  E.lhs_fn_name = obj->getString("fn_a").value_or("").str();
  if (E.lhs_fn_name.empty())
    return false;
  if (obj->get("a_ll_sha256") && obj->getString("a_ll_sha256") != StringRef(lhsHash))
    return false;
  if (auto *files = obj->getObject("files"))
    if (files->get("a.ll") && files->getString("a.ll") != StringRef(lhsHash))
      return false;
  auto hash = obj->getString("b_ll_sha256");
  if (auto *files = obj->getObject("files")) {
    if (files->get("b.ll") && files->getString("b.ll") != StringRef(E.rhs_ir_sha256))
      return false;
    if (!obj->get("b_ll_sha256"))
      hash = files->getString("b.ll");
  }
  return hash == StringRef(E.rhs_ir_sha256) &&
         obj->getInteger("bytes") == E.window_bytes;
}

static bool loadManifest(StringRef path, std::vector<ManifestEntry> &entries,
                         bool &hadInvalidEntry) {
  hadInvalidEntry = false;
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
  auto sv = root->getInteger("schema_version");
  if (!sv || *sv != 1) {
    errs() << "[pulse-superopt-pass] missing or unsupported manifest schema_version\n";
    return false;
  }
  const auto *arr = root->getArray("entries");
  if (!arr)
    return false;

  for (const auto &item : *arr) {
    const auto *obj = item.getAsObject();
    if (!obj) {
      hadInvalidEntry = true;
      continue;
    }
    auto fn = obj->getString("fn_name");
    auto lhs_sha = obj->getString("lhs_ir_sha256");
    auto rhs_path = obj->getString("rhs_ll_path");
    auto rhs_fn = obj->getString("rhs_fn_name");
    auto rhs_sha = obj->getString("rhs_ir_sha256");
    auto triple = obj->getString("target_triple");
    auto dl = obj->getString("data_layout");
    auto cc = obj->getInteger("calling_conv");
    auto fp = obj->getString("footprint");
    if (!fn || !lhs_sha || !rhs_path || !rhs_fn || !rhs_sha || !triple || triple->empty() || !dl || dl->empty() ||
        !cc || *cc < 0 || *cc > UINT32_MAX || !fp) {
      errs() << "[pulse-superopt-pass] skipping incomplete manifest entry (missing required fields or footprint)\n";
      hadInvalidEntry = true;
      continue;
    }
    if (*fp != "lhs-implied" && *fp != "window") {
      errs() << "[pulse-superopt-pass] skipping entry with unsupported footprint: "
             << *fp << " (only 'lhs-implied' and opted-in 'window' are allowed)\n";
      hadInvalidEntry = true;
      continue;
    }
    int64_t wb = obj->getInteger("window_bytes").value_or(-1);
    if (*fp == "window" && wb <= 0) {
      errs() << "[pulse-superopt-pass] skipping window entry without positive window_bytes\n";
      hadInvalidEntry = true;
      continue;
    }
    if (lhs_sha->size() != 64 || rhs_sha->size() != 64) {
      errs() << "[pulse-superopt-pass] skipping entry with invalid SHA-256\n";
      hadInvalidEntry = true;
      continue;
    }
    ManifestEntry e;
    e.fn_name = fn->str();
    e.lhs_ir_sha256 = lhs_sha->lower();
    e.rhs_ll_path = rhs_path->str();
    if (auto digest = obj->getString("bundle_digest"))
      e.bundle_digest = digest->lower();
    if (auto dir = obj->getString("bundle_dir"))
      e.bundle_dir = dir->str();
    e.rhs_fn_name = rhs_fn->str();
    e.rhs_ir_sha256 = rhs_sha->lower();
    e.target_triple = triple->str();
    e.data_layout = dl->str();
    e.calling_conv = static_cast<unsigned>(*cc);
    e.footprint = fp->str();
    e.window_bytes = wb;
    auto mode = obj->getString("replace_mode").value_or(obj->get("replace_mode") ? "" : "body");
    auto site = obj->getString("use_site").value_or("");
    if (obj->get("fused") && !obj->getBoolean("fused")) {
      errs() << "[pulse-superopt-pass] invalid fused flag for " << e.fn_name << "\n";
      hadInvalidEntry = true;
      continue;
    }
    if (mode == "callsite" && (site == "ne_zero" || site == "eq_zero" ||
                               site == "lt_16" || site == "ne_16") && obj->getBoolean("fused")) {
      e.site = site.str();
      e.fused = *obj->getBoolean("fused");
    } else if (mode != "body" || site != "none" || obj->getBoolean("fused").value_or(false)) {
      errs() << "[pulse-superopt-pass] invalid bundle binding for " << e.fn_name << "\n";
      hadInvalidEntry = true;
      continue;
    }
    if (wb < 0 || rhs_fn->empty() ||
        (obj->get("out_param") && !obj->getNull("out_param")) ||
        e.bundle_dir.empty() || e.bundle_digest.size() != 64 ||
        e.bundle_digest.find_first_not_of("0123456789abcdef") != std::string::npos ||
        !matchesBundle(e)) {
      errs() << "[pulse-superopt-pass] invalid bundle binding for " << e.fn_name << "\n";
      hadInvalidEntry = true;
      continue;
    }
    entries.push_back(std::move(e));
  }
  return true;
}

static bool bodyIsNoSync(const Function &F) {
  for (const Instruction &I : instructions(F)) {
    bool sync = isa<FenceInst>(I);
    if (auto *L = dyn_cast<LoadInst>(&I))
      sync |= L->isVolatile() || isStrongerThanMonotonic(L->getOrdering());
    if (auto *S = dyn_cast<StoreInst>(&I))
      sync |= S->isVolatile() || isStrongerThanMonotonic(S->getOrdering());
    if (auto *R = dyn_cast<AtomicRMWInst>(&I))
      sync |= R->isVolatile() || isStrongerThanMonotonic(R->getOrdering());
    if (auto *X = dyn_cast<AtomicCmpXchgInst>(&I))
      sync |= X->isVolatile() || isStrongerThanMonotonic(X->getSuccessOrdering()) ||
              isStrongerThanMonotonic(X->getFailureOrdering());
    if (auto *M = dyn_cast<MemIntrinsic>(&I))
      sync |= M->isVolatile();
    if (auto *CB = dyn_cast<CallBase>(&I))
      sync |= !CB->hasFnAttr(Attribute::NoSync);
    if (sync)
      return false;
  }
  return true;
}

static bool replaceFunctionBodyVerified(Module &M, Function &TargetF,
                                        const ManifestEntry &E) {
  if (E.footprint == "window") {
    const char *allowWin = std::getenv("PULSE_OPT_ALLOW_WINDOW");
    if (!allowWin || StringRef(allowWin) != "1") {
      errs() << "[pulse-superopt-pass] reject " << E.fn_name
             << ": manifest entry assumes caller-guaranteed " << E.window_bytes
             << "B read window (footprint='window'); set PULSE_OPT_ALLOW_WINDOW=1 to opt in\n";
      return false;
    }
  }
  if (TargetF.hasLocalLinkage() || TargetF.isDeclaration() || hasUnsupportedAbiAttrs(TargetF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": local linkage, declaration or unsupported ABI attributes\n";
    return false;
  }
  if (hasExternalDependency(TargetF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": LHS references external global, non-intrinsic function or context-sensitive intrinsic\n";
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

  // 2. Parse the owned hashed bytes into a temporary Module in the SAME LLVMContext.
  // Clang -O3 enables discardValueNames on its LLVMContext, which rejects textual `.ll`
  // unless temporarily disabled during parseIR.
  SMDiagnostic Err;
  LLVMContext &Ctx = M.getContext();
  const bool prevDiscard = Ctx.shouldDiscardValueNames();
  Ctx.setDiscardValueNames(false);
  auto LhsMod = parseIR(MemoryBufferRef(E.lhs_bytes, "pulse_opt_lhs.ll"), Err, Ctx);
  std::unique_ptr<Module> RhsMod =
      parseIR(MemoryBufferRef(E.rhs_bytes, "pulse_opt_rhs.ll"), Err, Ctx);
  Ctx.setDiscardValueNames(prevDiscard);
  Function *AF = LhsMod ? LhsMod->getFunction(E.lhs_fn_name) : nullptr;
  if (!AF || AF->isDeclaration() || verifyFunction(*AF, &errs()) || LhsMod->getDataLayoutStr() != E.data_layout ||
      LhsMod->getTargetTriple().normalize() != M.getTargetTriple().normalize() ||
      hasUnsupportedAbiAttrs(*AF) || hasExternalDependency(*AF) ||
      AF->getFunctionType() != TargetF.getFunctionType() ||
      AF->getCallingConv() != TargetF.getCallingConv() || !abiSignZeroExtMatch(TargetF, *AF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name << ": incompatible bundle LHS\n";
    return false;
  }
  for (unsigned i = 0; i < TargetF.arg_size(); ++i)
    if (requiresStrongerArgs(TargetF.getAttributes().getParamAttrs(i), AF->getAttributes().getParamAttrs(i))) {
      errs() << "[pulse-superopt-pass] reject stronger bundle LHS argument precondition\n";
      return false;
    }
  if (TargetF.hasFnAttribute(Attribute::NoImplicitFloat)) {
    errs() << "[pulse-superopt-pass] reject noimplicitfloat target\n";
    return false;
  }
  for (auto K : {Attribute::NullPointerIsValid, Attribute::StrictFP, Attribute::Convergent,
                 Attribute::Speculatable, Attribute::NoSync, Attribute::NoUnwind}) {
    // O3 can infer nosync after the early hook. Check the bodies before
    // accepting that inference and enforce it on the replacement below.
    if (K == Attribute::NoSync && AF->hasFnAttribute(K) && !TargetF.hasFnAttribute(K) &&
        bodyIsNoSync(TargetF) && bodyIsNoSync(*AF))
      continue;
    if (AF->hasFnAttribute(K) != TargetF.hasFnAttribute(K)) {
      errs() << "[pulse-superopt-pass] reject " << E.fn_name << ": LHS semantic attribute mismatch: "
             << Attribute::getNameFromAttrKind(K) << "\n";
      return false;
    }
  }
  if (!RhsMod) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": failed to parse RHS IR: ";
    Err.print("pulse-superopt-pass", errs());
    return false;
  }
  if (RhsMod->getDataLayoutStr() != E.data_layout ||
      RhsMod->getTargetTriple().normalize() != M.getTargetTriple().normalize()) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS module target triple/data_layout mismatch\n";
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
           << ": RHS references external global, non-intrinsic function or context-sensitive intrinsic\n";
    return false;
  }
  if (RhsF->getFunctionType() != TargetF.getFunctionType() ||
      RhsF->getCallingConv() != TargetF.getCallingConv() ||
      !abiSignZeroExtMatch(TargetF, *RhsF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS FunctionType/CallingConv/ABI ext attribute mismatch\n";
    return false;
  }
  for (auto K : {Attribute::NoUndef, Attribute::NonNull, Attribute::Range, Attribute::NoFPClass,
                 Attribute::Alignment, Attribute::Dereferenceable, Attribute::DereferenceableOrNull})
    if (TargetF.hasRetAttribute(K) && TargetF.getAttributes().getRetAttrs().getAttribute(K) !=
                                          RhsF->getAttributes().getRetAttrs().getAttribute(K)) {
      errs() << "[pulse-superopt-pass] reject incompatible return contract\n";
      return false;
    }
  for (unsigned i = 0; i < TargetF.arg_size(); ++i) {
    auto L = TargetF.getAttributes().getParamAttrs(i);
    auto R = RhsF->getAttributes().getParamAttrs(i);
    for (auto K : {Attribute::Captures, Attribute::Returned})
      if (L.hasAttribute(K) && L.getAttribute(K) != R.getAttribute(K)) {
        errs() << "[pulse-superopt-pass] reject incompatible argument contract\n";
        return false;
      }
    for (Attribute A : R) {
      if (!A.isStringAttribute()) {
        switch (A.getKindAsEnum()) {
        case Attribute::SExt:
        case Attribute::ZExt:
        case Attribute::NonNull:
        case Attribute::NoUndef:
        case Attribute::NoAlias:
        case Attribute::Alignment:
        case Attribute::Dereferenceable:
        case Attribute::DereferenceableOrNull:
        case Attribute::NoFPClass:
        case Attribute::Range:
        case Attribute::Returned:
        case Attribute::Captures:
        case Attribute::ReadOnly:
        case Attribute::WriteOnly:
        case Attribute::ReadNone:
        case Attribute::NoFree:
          continue;
        default:
          break;
        }
      }
      errs() << "[pulse-superopt-pass] reject unsupported RHS argument attribute: " << A.getAsString() << "\n";
      return false;
    }
    if (requiresStrongerArgs(L, R, i == 0 && E.footprint == "window" ? E.window_bytes : 0)) {
      errs() << "[pulse-superopt-pass] reject " << E.fn_name << ": stronger RHS argument precondition\n";
      return false;
    }
  }
  if (TargetF.hasFnAttribute(Attribute::NullPointerIsValid) != RhsF->hasFnAttribute(Attribute::NullPointerIsValid) ||
      TargetF.hasFnAttribute(Attribute::StrictFP) != RhsF->hasFnAttribute(Attribute::StrictFP) ||
      TargetF.hasFnAttribute(Attribute::Convergent) != RhsF->hasFnAttribute(Attribute::Convergent) ||
      TargetF.hasFnAttribute(Attribute::Speculatable) != RhsF->hasFnAttribute(Attribute::Speculatable) ||
      TargetF.getFnAttribute(Attribute::VScaleRange) != RhsF->getFnAttribute(Attribute::VScaleRange) ||
      TargetF.getFnAttribute("denormal-fp-math") != RhsF->getFnAttribute("denormal-fp-math") ||
      TargetF.getFnAttribute("denormal-fp-math-f32") != RhsF->getFnAttribute("denormal-fp-math-f32")) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name << ": semantic attribute mismatch\n";
    return false;
  }
  if (!rhsFeaturesSubsetOfLhs(TargetF, *RhsF)) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS requires target-features not enabled on LHS (SIGILL guard)\n";
    return false;
  }
  if (verifyFunction(*RhsF, &errs())) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": RHS function failed pre-clone IR verification\n";
    return false;
  }

  for (const BasicBlock &BB : TargetF)
    if (BB.hasAddressTaken()) {
      errs() << "[pulse-superopt-pass] reject address-taken block in " << E.fn_name << "\n";
      return false;
    }

  const bool willReturn = TargetF.hasFnAttribute(Attribute::WillReturn);
  if (willReturn)
    for (auto It = scc_begin(RhsF); !It.isAtEnd(); ++It)
      if (It.hasCycle()) {
        errs() << "[pulse-superopt-pass] reject possible cycle under willreturn\n";
        return false;
      }
  for (const Instruction &I : instructions(*RhsF)) {
    if ((TargetF.doesNotThrow() && I.mayThrow()) || (willReturn && !I.willReturn())) {
      errs() << "[pulse-superopt-pass] reject incompatible nounwind/willreturn\n";
      return false;
    }
  }
  if ((TargetF.hasFnAttribute(Attribute::NoSync) || AF->hasFnAttribute(Attribute::NoSync)) &&
      !bodyIsNoSync(*RhsF)) {
    errs() << "[pulse-superopt-pass] reject incompatible nosync\n";
    return false;
  }

  // Without pointer provenance, conservatively treat every access as potentially
  // through each restricted argument, including accesses via calls or casts.
  const auto effects = TargetF.getMemoryEffects();
  bool forbidRead = false, forbidWrite = false;
  for (auto loc : MemoryEffects::locations()) {
    forbidRead |= !isRefSet(effects.getModRef(loc));
    forbidWrite |= !isModSet(effects.getModRef(loc));
  }
  for (const Argument &A : TargetF.args()) {
    forbidRead |= A.hasAttribute(Attribute::ReadNone) || A.hasAttribute(Attribute::WriteOnly);
    forbidWrite |= A.hasAttribute(Attribute::ReadNone) || A.hasAttribute(Attribute::ReadOnly);
  }
  for (const Instruction &I : instructions(*RhsF))
    if ((forbidRead && I.mayReadFromMemory()) || (forbidWrite && I.mayWriteToMemory())) {
      errs() << "[pulse-superopt-pass] reject incompatible memory effects for " << E.fn_name << "\n";
      return false;
    }

  // 3. Stage clone into an ISOLATED temporary Module BEFORE touching M at all,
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
      if (auto *Existing = M.getNamedValue(Callee->getName())) {
        auto *Fn = dyn_cast<Function>(Existing);
        if (!Fn || !Fn->isDeclaration() || Fn->getFunctionType() != Callee->getFunctionType() ||
            Fn->getAttributes() != Callee->getAttributes()) {
          errs() << "[pulse-superopt-pass] reject intrinsic declaration mismatch\n";
          return false;
        }
      }
      StageMap[Callee] = StageMod->getOrInsertFunction(
          Callee->getName(), Callee->getFunctionType(), Callee->getAttributes()).getCallee();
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
  StagedF->setAttributes(TargetF.getAttributes());
  if (verifyFunction(*StagedF, &errs())) {
    errs() << "[pulse-superopt-pass] reject " << E.fn_name
           << ": staged clone failed IR verification (module untouched)\n";
    return false;
  }

  SmallVector<CallInst *, 8> Sites;
  if (!E.site.empty()) {
    if (!TargetF.getReturnType()->isIntegerTy(32) || TargetF.isInterposable())
      return false;
    auto Pred = E.site == "lt_16" ? ICmpInst::ICMP_ULT :
                E.site == "eq_zero" ? ICmpInst::ICMP_EQ : ICmpInst::ICMP_NE;
    unsigned Limit = (E.site == "lt_16" || E.site == "ne_16") ? 16 : 0;
    for (User *U : TargetF.users()) {
      auto *Call = dyn_cast<CallInst>(U);
      if (!Call || Call->getCalledFunction() != &TargetF || !Call->hasOneUse() ||
          Call->getFunctionType() != TargetF.getFunctionType() ||
          Call->getFunction() == &TargetF || Call->hasOperandBundles() ||
          Call->getCallingConv() != TargetF.getCallingConv() || Call->isMustTailCall())
        continue;
      auto *Cmp = dyn_cast<ICmpInst>(*Call->user_begin());
      if (!Cmp || Cmp->getPredicate() != Pred || Cmp->getOperand(0) != Call)
        continue;
      auto *K = dyn_cast<ConstantInt>(Cmp->getOperand(1));
      if (K && K->equalsInt(Limit))
        Sites.push_back(Call);
    }
    if (Sites.empty())
      return false;
  }

  // 4. Commit verified staged body into TargetF while PRESERVING LHS function
  // attributes (hardening attrs like branch-target-enforcement, sign-return-address,
  // stack-protector, target-features), visibility, section, linkage, and dso_local.
  const AttributeList savedAttrs = TargetF.getAttributes();
  const GlobalValue::LinkageTypes savedLinkage = TargetF.getLinkage();
  const GlobalValue::VisibilityTypes savedVis = TargetF.getVisibility();
  const auto savedDLL = TargetF.getDLLStorageClass();
  const auto savedAddr = TargetF.getUnnamedAddr();
  const auto savedAlign = TargetF.getAlign();
  auto *savedComdat = TargetF.getComdat();
  const bool savedDsoLocal = TargetF.isDSOLocal();
  const std::string savedSection = TargetF.getSection().str();

  ValueToValueMapTy CommitMap;
  for (Instruction &I : instructions(*StagedF)) {
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      Function *Callee = CB->getCalledFunction();
      if (Callee && Callee->isIntrinsic()) {
        CommitMap[Callee] = M.getOrInsertFunction(
            Callee->getName(), Callee->getFunctionType(), Callee->getAttributes()).getCallee();
      }
    }
  }
  Function *Dest = &TargetF;
  if (!Sites.empty())
    Dest = Function::Create(TargetF.getFunctionType(), GlobalValue::InternalLinkage,
                            TargetF.getName() + ".pulse", &M);
  auto SArgIt = StagedF->arg_begin();
  for (Argument &TArg : Dest->args()) {
    CommitMap[&*SArgIt] = &TArg;
    ++SArgIt;
  }
  if (Sites.empty())
    TargetF.deleteBody();
  SmallVector<ReturnInst *, 8> CommitReturns;
  CloneFunctionInto(Dest, StagedF, CommitMap,
                    CloneFunctionChangeType::DifferentModule, CommitReturns);
  if (!Sites.empty()) {
    Dest->setAttributes(savedAttrs);
    Dest->setCallingConv(TargetF.getCallingConv());
    Dest->setLinkage(GlobalValue::InternalLinkage);
    Dest->setDSOLocal(true);
    SmallPtrSet<Function *, 8> Callers;
    for (CallInst *Call : Sites) {
      Callers.insert(Call->getFunction());
      Call->setCalledFunction(Dest);
      if (E.fused) {
        auto *Cmp = cast<ICmpInst>(*Call->user_begin());
        Cmp->setSameSign(false);
        Cmp->setPredicate(ICmpInst::ICMP_NE);
        Cmp->setOperand(1, ConstantInt::get(Call->getType(), 0));
        Call->removeRetAttr(Attribute::Range);
        Call->setMetadata(LLVMContext::MD_range, nullptr);
      }
    }
    for (Function *Caller : Callers)
      if (verifyFunction(*Caller, &errs()))
        report_fatal_error(Twine("[pulse-superopt-pass] invalid rewritten caller ") + Caller->getName());
    errs() << "[pulse-superopt-pass] APPLIED " << Sites.size() << " verified callsite(s) for " << E.fn_name << "\n";
    return true;
  }
  TargetF.setAttributes(savedAttrs);
  TargetF.setLinkage(savedLinkage);
  TargetF.setVisibility(savedVis);
  TargetF.setDLLStorageClass(savedDLL);
  TargetF.setUnnamedAddr(savedAddr);
  TargetF.setAlignment(savedAlign);
  TargetF.setComdat(savedComdat);
  TargetF.setDSOLocal(savedDsoLocal);
  TargetF.setSection(savedSection);

  errs() << "[pulse-superopt-pass] APPLIED verified replacement for "
         << E.fn_name << " (lhs=" << actualLhsSha.substr(0, 12)
         << " rhs=" << E.rhs_ir_sha256.substr(0, 12) << ")\n";
  return true;
}

class PulseSuperoptPass : public PassInfoMixin<PulseSuperoptPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const char *manifestPath = std::getenv("PULSE_OPT_MANIFEST");
    const bool hasManifest = manifestPath && *manifestPath;

    const char *strictEnv = std::getenv("PULSE_OPT_STRICT");
    const bool strictMode = (strictEnv && StringRef(strictEnv) == "1");

    std::vector<ManifestEntry> entries;
    bool hadInvalidEntry = false;
    const bool loaded = hasManifest && loadManifest(manifestPath, entries, hadInvalidEntry) && !entries.empty();
    if (strictMode && hasManifest && (!loaded || hadInvalidEntry))
      report_fatal_error("[pulse-superopt-pass] PULSE_OPT_STRICT=1: failed to load manifest or encountered invalid entry");

    // Dedicated file output for early-pipeline LHS metadata (immune to `#line` stderr spoofing)
    if (const char *dumpFile = std::getenv("PULSE_OPT_DUMP_LHS_FILE")) {
      if (dumpFile[0] != '\0') {
        if (sys::fs::exists(dumpFile)) {
          M.getContext().emitError("pulse-opt: metadata destination already exists");
          return PreservedAnalyses::all();
        }
        if (M.getSourceFileName() == dumpFile || sys::fs::equivalent(M.getSourceFileName(), dumpFile) ||
            M.getModuleIdentifier() == dumpFile || sys::fs::equivalent(M.getModuleIdentifier(), dumpFile)) {
          errs() << "pulse-opt: metadata path overlaps input module\n";
          return PreservedAnalyses::all();
        }
        if (sys::fs::is_symlink_file(dumpFile)) {
          errs() << "pulse-opt: refusing metadata symlink\n";
          return PreservedAnalyses::all();
        }
        if (hasManifest) {
          const char *manifest = manifestPath;
          if (!loaded || hadInvalidEntry)
            return PreservedAnalyses::all();
          for (const auto &entry : entries) {
            if (!entry.bundle_dir.empty()) {
              namespace fs = std::filesystem;
              std::error_code ec;
              auto dest = fs::weakly_canonical(fs::absolute(dumpFile, ec), ec);
              if (ec)
                return PreservedAnalyses::all();
              for (auto dir = dest; ; dir = dir.parent_path()) {
                if (sys::fs::equivalent(dir.string(), entry.bundle_dir)) {
                  errs() << "pulse-opt: metadata path overlaps bundle\n";
                  return PreservedAnalyses::all();
                }
                if (dir == dir.root_path())
                  break;
              }
            }
            if (entry.rhs_ll_path == dumpFile || sys::fs::equivalent(entry.rhs_ll_path, dumpFile)) {
              errs() << "pulse-opt: metadata path overlaps RHS\n";
              return PreservedAnalyses::all();
            }
          }
          if (StringRef(manifest) == dumpFile || sys::fs::equivalent(manifest, dumpFile)) {
            errs() << "pulse-opt: metadata path overlaps manifest\n";
            return PreservedAnalyses::all();
          }
        }
        const char *filterFn = std::getenv("PULSE_OPT_DUMP_LHS_HASH");
        StringRef target = (filterFn && filterFn[0] != '\0') ? StringRef(filterFn) : StringRef("*");
        json::Array arr;
        for (Function &F : M) {
          if (F.isDeclaration())
            continue;
          if (target == "*" || F.getName() == target) {
            std::string ir = serializeFunctionIR(F);
            json::Object info;
            info["context_intrinsic"] = hasContextIntrinsic(F);
            info["fn_name"] = F.getName().str();
            info["lhs_ir_sha256"] = sha256Hex(ir);
            info["target_triple"] = M.getTargetTriple().str();
            info["data_layout"] = M.getDataLayoutStr();
            info["calling_conv"] = static_cast<int64_t>(F.getCallingConv());
            arr.push_back(std::move(info));
          }
        }
        SmallString<256> temp;
        int fd;
        if (auto EC = sys::fs::createUniqueFile(Twine(dumpFile) + ".%%%%%%", fd, temp)) {
          errs() << "pulse-opt: metadata creation failed: " << EC.message() << "\n";
          return PreservedAnalyses::all();
        }
        raw_fd_ostream out(fd, true);
        out << json::Value(std::move(arr)) << "\n";
        out.close();
        // Publish without replacing a file created after the existence check.
        if (out.has_error() || sys::fs::create_hard_link(temp, dumpFile)) {
          out.clear_error();
          sys::fs::remove(temp);
          M.getContext().emitError("pulse-opt: metadata publication failed");
          return PreservedAnalyses::all();
        }
        sys::fs::remove(temp);
      }
    } else if (const char *dumpFn = std::getenv("PULSE_OPT_DUMP_LHS_HASH")) {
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

    if (!loaded)
      return PreservedAnalyses::all();

    bool changed = false;
    for (const auto &E : entries) {
      if (Function *F = M.getFunction(E.fn_name)) {
        if (replaceFunctionBodyVerified(M, *F, E)) {
          changed = true;
        } else if (strictMode) {
          report_fatal_error(Twine("[pulse-superopt-pass] PULSE_OPT_STRICT=1: rejected replacement for ") + E.fn_name);
        }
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
      "2.1.0",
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
