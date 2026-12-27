---- MODULE BundlePublish ----
EXTENDS Naturals, FiniteSets

(*
 * Multi-step model of atomic bundle publication, concurrent replay verification,
 * checker upgrades, TU context binding (e.g. __INCLUDE_LEVEL__ drift),
 * TU Translation Validation (TV) cache gating for --cached-only (including
 * header/-imacros/evidence/width/target-set TV context binding), and C vs C++
 * language-mode drift (e.g. clang++ / -x c++ / --driver-mode=g++ on a .c file).
 *
 * Unlike a single-step tautology, the reader executes a multi-step protocol:
 *   ReaderStartRead -> ReaderVerify -> (ReaderApply | CachedOnlyApply | *Reject)
 * allowing TamperPublished, UpgradeChecker, RunTVPass/RunTVReject,
 * LangModeDrift, and TVContextDrift to interleave between steps.
 *
 * Fault-injection constants (all FALSE in the verified BundlePublish.cfg):
 *   AllowStaleApply         - skip active-checker recheck at Apply (TOCTOU on upgrade)
 *   AllowContextDrift       - skip TU context binding check (models cache c_code drift)
 *   AllowCachedOnlyTVBypass - skip persisted TV-pass & C-language-mode gate in --cached-only
 *   AllowTVContextDrift     - skip TV validation-context binding check (header/evidence/width drift)
 *)

CONSTANTS
  OverwriteLive, SkipReplay,
  Checkers,                \* e.g. {"v1", "v2"}
  AllowStaleApply,         \* BOOLEAN: TRUE injects stale-checker apply bug
  AllowContextDrift,       \* BOOLEAN: TRUE injects TU context drift bug
  AllowCachedOnlyTVBypass, \* BOOLEAN: TRUE injects --cached-only TV/lang bypass bug
  AllowStaleTVVersion,
  AllowTVContextDrift      \* BOOLEAN: TRUE injects stale TV-context reuse bug

VARIABLES
  generation, index, phase, flag, proof, accepted,
  stagingState,           \* "empty" | "partial" | "complete"
  stagingChecker,         \* element of Checkers
  publishedState,         \* "none" | "valid" | "tampered"
  publishedChecker,       \* element of Checkers
  publishedContext,       \* "same" | "drifted"
  publishedLang,          \* "c" | "cpp"
  activeChecker,          \* element of Checkers
  activeLang,             \* "c" | "cpp"
  activeTvContext,        \* "ctxA" | "ctxB" (header/-imacros/evidence/width/targets)
  tvRecord,               \* "none" | "verified" | "rejected"
  tvRecordLang,           \* "c" | "cpp"
  tvRecordContext,        \* "ctxA" | "ctxB" (context bound into tvRecord)
  readerPhase,            \* "idle" | "verifying" | "verified"
  bufState,               \* "none" | "valid" | "tampered"
  bufChecker,             \* element of Checkers
  bufContext,             \* "same" | "drifted"
  bufLang,                \* "c" | "cpp"
  readerVerdict,          \* "idle" | "accepted" | "rejected"
  appliedState,           \* "none" | "valid" | "tampered"
  appliedChecker,         \* element of Checkers
  appliedActiveChecker,   \* element of Checkers (activeChecker at Apply time)
  appliedContext,         \* "same" | "drifted"
  appliedTvStatus,        \* "none" | "verified" | "rejected"
  appliedLang,            \* "c" | "cpp"
  appliedActiveLang,      \* "c" | "cpp"
  appliedTvContext,       \* "ctxA" | "ctxB" (tvRecordContext at Apply time)
  currentTvVersion, tvRecordVersion, appliedTvVersionOK,
  appliedActiveTvContext  \* "ctxA" | "ctxB" (activeTvContext at Apply time)

baseVars == <<stagingState, stagingChecker, publishedState, publishedChecker,
          publishedContext, publishedLang, activeChecker, activeLang,
          activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
          readerPhase, bufState, bufChecker, bufContext, bufLang,
          readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
          appliedContext, appliedTvStatus, appliedLang, appliedActiveLang,
          appliedTvContext, appliedActiveTvContext>>

versionVars == <<currentTvVersion, tvRecordVersion, appliedTvVersionOK>>
protocol == <<baseVars, versionVars>>
faultVars == <<generation, index, phase, flag, proof, accepted>>
vars == <<protocol, faultVars>>

FaultInit ==
  /\ generation = {"old"}
  /\ index = "old"
  /\ phase = "ready"
  /\ flag = FALSE
  /\ proof = FALSE
  /\ accepted = FALSE

PublishGeneration ==
  /\ phase = "ready"
  /\ generation' = IF OverwriteLive THEN {"new"} ELSE {"old", "new"}
  /\ phase' = "published"
  /\ UNCHANGED <<index, flag, proof, accepted>>

FinishIndex ==
  /\ phase = "published"
  /\ phase' \in {"commit", "failure", "crash"}
  /\ index' = IF phase' = "commit" THEN "new" ELSE index
  /\ generation' = IF phase' = "crash" THEN generation ELSE generation \cap {index'}
  /\ UNCHANGED <<flag, proof, accepted>>

\* A delayed failure must preserve a committed proof and its index.
LateFailure ==
  /\ phase = "commit"
  /\ proof
  /\ phase' = "late"
  /\ generation' = IF OverwriteLive THEN {} ELSE generation
  /\ UNCHANGED <<index, flag, proof, accepted>>

TVStep ==
  /\ UNCHANGED <<generation, index, phase>>
  /\ \/ /\ proof' \in BOOLEAN
        /\ flag' = proof'
        /\ accepted' = FALSE
     \/ /\ flag' = TRUE
        /\ UNCHANGED <<proof, accepted>>
     \/ /\ accepted' = (flag /\ (SkipReplay \/ proof))
        /\ UNCHANGED <<flag, proof>>

IndexIntact == phase \in {"commit", "failure", "crash", "late"} => index \in generation
ReplayRequired == accepted => proof

Init ==
  /\ currentTvVersion \in Checkers
  /\ tvRecordVersion = currentTvVersion
  /\ appliedTvVersionOK = TRUE
  /\ stagingState = "empty"
  /\ stagingChecker \in Checkers
  /\ publishedState = "none"
  /\ publishedChecker = stagingChecker
  /\ publishedContext = "same"
  /\ publishedLang = "c"
  /\ activeChecker = stagingChecker
  /\ activeLang = "c"
  /\ activeTvContext = "ctxA"
  /\ tvRecord = "none"
  /\ tvRecordLang = "c"
  /\ tvRecordContext = "ctxA"
  /\ readerPhase = "idle"
  /\ bufState = "none"
  /\ bufChecker = stagingChecker
  /\ bufContext = "same"
  /\ bufLang = "c"
  /\ readerVerdict = "idle"
  /\ appliedState = "none"
  /\ appliedChecker = stagingChecker
  /\ appliedActiveChecker = stagingChecker
  /\ appliedContext = "same"
  /\ appliedTvStatus = "none"
  /\ appliedLang = "c"
  /\ appliedActiveLang = "c"
  /\ appliedTvContext = "ctxA"
  /\ appliedActiveTvContext = "ctxA"

WritePartial ==
  /\ stagingState = "empty"
  /\ stagingState' = "partial"
  /\ stagingChecker' = activeChecker
  /\ UNCHANGED <<publishedState, publishedChecker, publishedContext, publishedLang,
                 activeChecker, activeLang, activeTvContext, tvRecord, tvRecordLang,
                 tvRecordContext, readerPhase, bufState, bufChecker, bufContext,
                 bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

FinishStaging ==
  /\ stagingState = "partial"
  /\ stagingState' = "complete"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, publishedContext,
                 publishedLang, activeChecker, activeLang, activeTvContext, tvRecord,
                 tvRecordLang, tvRecordContext, readerPhase, bufState, bufChecker,
                 bufContext, bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

CrashStaging ==
  /\ stagingState \in {"partial", "complete"}
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, publishedContext,
                 publishedLang, activeChecker, activeLang, activeTvContext, tvRecord,
                 tvRecordLang, tvRecordContext, readerPhase, bufState, bufChecker,
                 bufContext, bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

AtomicPublish ==
  /\ stagingState = "complete"
  /\ publishedState' = "valid"
  /\ publishedChecker' = stagingChecker
  /\ publishedContext' = "same"
  /\ publishedLang' = "c"
  /\ tvRecord' = "none"
  /\ tvRecordLang' = "c"
  /\ tvRecordContext' = activeTvContext
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, activeChecker, activeLang, activeTvContext,
                 readerPhase, bufState, bufChecker, bufContext, bufLang,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext, appliedTvStatus, appliedLang, appliedActiveLang,
                 appliedTvContext, appliedActiveTvContext>>

TamperPublished ==
  /\ publishedState = "valid"
  /\ publishedState' = "tampered"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedChecker, publishedContext,
                 publishedLang, activeChecker, activeLang, activeTvContext, tvRecord,
                 tvRecordLang, tvRecordContext, readerPhase, bufState, bufChecker,
                 bufContext, bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Attacker crafts cache c_code whose semantics drift between replay and TU apply
\* (e.g. #if __INCLUDE_LEVEL__ > 0): bundle replay still sees "valid", but TU context drifts.
InjectContextDrift ==
  /\ publishedState = "valid"
  /\ publishedContext = "same"
  /\ publishedContext' = "drifted"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedLang, activeChecker, activeLang, activeTvContext, tvRecord,
                 tvRecordLang, tvRecordContext, readerPhase, bufState, bufChecker,
                 bufContext, bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

UpgradeChecker ==
  /\ \E c \in Checkers : c # activeChecker /\ activeChecker' = c
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeLang, activeTvContext,
                 tvRecord, tvRecordLang, tvRecordContext, readerPhase, bufState,
                 bufChecker, bufContext, bufLang, readerVerdict, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Compiler invocation switches between C (clang) and C++ (clang++ / -x c++ / --driver-mode=g++).
LangModeDrift ==
  /\ activeLang' = IF activeLang = "c" THEN "cpp" ELSE "c"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeTvContext,
                 tvRecord, tvRecordLang, tvRecordContext, readerPhase, bufState,
                 bufChecker, bufContext, bufLang, readerVerdict, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Header, -imacros, evidence, width_bytes, or target set changes between builds.
TVContextDrift ==
  /\ activeTvContext' = IF activeTvContext = "ctxA" THEN "ctxB" ELSE "ctxA"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 tvRecord, tvRecordLang, tvRecordContext, readerPhase, bufState,
                 bufChecker, bufContext, bufLang, readerVerdict, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Normal build TU Translation Validation passes and binds the active TV context.
RunTVPass ==
  /\ publishedState = "valid"
  /\ publishedContext = "same"
  /\ publishedLang = "c"
  /\ activeLang = "c"
  /\ tvRecord' = "verified"
  /\ tvRecordLang' = "c"
  /\ tvRecordContext' = activeTvContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, readerPhase, bufState, bufChecker, bufContext,
                 bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Normal build TU Translation Validation rejects (e.g. -O3 !tbaa or C++ mismatch).
RunTVReject ==
  /\ publishedState # "none"
  /\ tvRecord' = "rejected"
  /\ tvRecordLang' = activeLang
  /\ tvRecordContext' = activeTvContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, readerPhase, bufState, bufChecker, bufContext,
                 bufLang, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext, appliedTvStatus,
                 appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Step 1: Reader snapshots published bundle into memory.
ReaderStartRead ==
  /\ readerPhase = "idle"
  /\ publishedState # "none"
  /\ readerPhase' = "verifying"
  /\ bufState' = publishedState
  /\ bufChecker' = publishedChecker
  /\ bufContext' = publishedContext
  /\ bufLang' = publishedLang
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext, appliedTvStatus, appliedLang, appliedActiveLang,
                 appliedTvContext, appliedActiveTvContext>>

\* Step 2a: Reader verifies snapshot integrity and checker match.
ReaderVerifyPass ==
  /\ readerPhase = "verifying"
  /\ bufState = "valid"
  /\ bufChecker = activeChecker
  /\ readerPhase' = "verified"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 bufState, bufChecker, bufContext, bufLang, readerVerdict,
                 appliedState, appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Step 2b: Reader rejects tampered or mismatched-checker snapshot.
ReaderVerifyFail ==
  /\ readerPhase = "verifying"
  /\ (bufState # "valid" \/ bufChecker # activeChecker)
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "rejected"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 bufState, bufChecker, bufContext, bufLang, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

\* Step 3a: Normal-build apply after active TV pass and final commit guards.
ReaderApply ==
  /\ readerPhase = "verified"
  /\ (AllowStaleApply \/ bufChecker = activeChecker)
  /\ (AllowContextDrift \/ bufContext = "same")
  /\ tvRecord = "verified"
  /\ tvRecordLang = "c"
  /\ bufLang = "c"
  /\ activeLang = "c"
  /\ (AllowTVContextDrift \/ tvRecordContext = activeTvContext)
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "accepted"
  /\ appliedState' = bufState
  /\ appliedChecker' = bufChecker
  /\ appliedActiveChecker' = activeChecker
  /\ appliedContext' = bufContext
  /\ appliedTvStatus' = tvRecord
  /\ appliedLang' = bufLang
  /\ appliedActiveLang' = activeLang
  /\ appliedTvContext' = tvRecordContext
  /\ appliedActiveTvContext' = activeTvContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 bufState, bufChecker, bufContext, bufLang>>

\* Step 3b: --cached-only apply (must verify persisted TV-pass record, TV context, and C language mode).
CachedOnlyApply ==
  /\ readerPhase = "verified"
  /\ (AllowStaleApply \/ bufChecker = activeChecker)
  /\ (AllowContextDrift \/ bufContext = "same")
  /\ (AllowCachedOnlyTVBypass \/ (tvRecord = "verified" /\ tvRecordLang = "c" /\ bufLang = "c" /\ activeLang = "c"))
  /\ (AllowTVContextDrift \/ tvRecordContext = activeTvContext)
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "accepted"
  /\ appliedState' = bufState
  /\ appliedChecker' = bufChecker
  /\ appliedActiveChecker' = activeChecker
  /\ appliedContext' = bufContext
  /\ appliedTvStatus' = tvRecord
  /\ appliedLang' = bufLang
  /\ appliedActiveLang' = activeLang
  /\ appliedTvContext' = tvRecordContext
  /\ appliedActiveTvContext' = activeTvContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 bufState, bufChecker, bufContext, bufLang>>

\* Step 3c: Reader aborts apply when checker upgraded, context drifted, TV missing/rejected,
\* TV validation context drifted, or C++ mode active.
ReaderApplyReject ==
  /\ readerPhase = "verified"
  /\ (bufChecker # activeChecker
      \/ bufContext # "same"
      \/ tvRecord # "verified"
      \/ tvRecordLang # "c"
      \/ tvRecordVersion # currentTvVersion
      \/ tvRecordContext # activeTvContext
      \/ bufLang # "c"
      \/ activeLang # "c")
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "rejected"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, publishedLang, activeChecker, activeLang,
                 activeTvContext, tvRecord, tvRecordLang, tvRecordContext,
                 bufState, bufChecker, bufContext, bufLang, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext,
                 appliedTvStatus, appliedLang, appliedActiveLang, appliedTvContext,
                 appliedActiveTvContext>>

OtherStep ==
  \/ WritePartial
  \/ FinishStaging
  \/ CrashStaging
  \/ TamperPublished
  \/ InjectContextDrift
  \/ UpgradeChecker
  \/ LangModeDrift
  \/ TVContextDrift
  \/ ReaderStartRead
  \/ ReaderVerifyPass
  \/ ReaderVerifyFail
  \/ ReaderApplyReject

\* Upgrading TV alone leaves the published proof checker unchanged.
Next ==
  \/ (OtherStep /\ UNCHANGED versionVars)
  \/ /\ currentTvVersion' \in Checkers
     /\ UNCHANGED <<baseVars, tvRecordVersion, appliedTvVersionOK>>
  \/ /\ (AtomicPublish \/ RunTVPass \/ RunTVReject)
     /\ tvRecordVersion' = currentTvVersion
     /\ UNCHANGED <<currentTvVersion, appliedTvVersionOK>>
  \/ /\ (ReaderApply \/ CachedOnlyApply)
     /\ (AllowStaleTVVersion \/ tvRecordVersion = currentTvVersion)
     /\ appliedTvVersionOK' = (tvRecordVersion = currentTvVersion)
     /\ UNCHANGED <<currentTvVersion, tvRecordVersion>>

Spec == (Init /\ FaultInit) /\ [][Next /\ UNCHANGED faultVars]_vars

\* Check independent storage and replay faults without multiplying the reader state space.
FaultSpec == (Init /\ FaultInit) /\ [][(PublishGeneration \/ FinishIndex \/ LateFailure \/ TVStep) /\ UNCHANGED protocol]_vars

TypeOK ==
  /\ currentTvVersion \in Checkers
  /\ tvRecordVersion \in Checkers
  /\ appliedTvVersionOK \in BOOLEAN
  /\ stagingState \in {"empty", "partial", "complete"}
  /\ stagingChecker \in Checkers
  /\ publishedState \in {"none", "valid", "tampered"}
  /\ publishedChecker \in Checkers
  /\ publishedContext \in {"same", "drifted"}
  /\ publishedLang \in {"c", "cpp"}
  /\ activeChecker \in Checkers
  /\ activeLang \in {"c", "cpp"}
  /\ activeTvContext \in {"ctxA", "ctxB"}
  /\ tvRecord \in {"none", "verified", "rejected"}
  /\ tvRecordLang \in {"c", "cpp"}
  /\ tvRecordContext \in {"ctxA", "ctxB"}
  /\ readerPhase \in {"idle", "verifying", "verified"}
  /\ bufState \in {"none", "valid", "tampered"}
  /\ bufChecker \in Checkers
  /\ bufContext \in {"same", "drifted"}
  /\ bufLang \in {"c", "cpp"}
  /\ readerVerdict \in {"idle", "accepted", "rejected"}
  /\ appliedState \in {"none", "valid", "tampered"}
  /\ appliedChecker \in Checkers
  /\ appliedActiveChecker \in Checkers
  /\ appliedContext \in {"same", "drifted"}
  /\ appliedTvStatus \in {"none", "verified", "rejected"}
  /\ appliedLang \in {"c", "cpp"}
  /\ appliedActiveLang \in {"c", "cpp"}
  /\ appliedTvContext \in {"ctxA", "ctxB"}
  /\ appliedActiveTvContext \in {"ctxA", "ctxB"}

\* Core safety invariant: every accepted replacement was applied from a valid
\* snapshot matching the active checker at Apply time, with no TU context drift,
\* with a verified TV record matching the active TV context (header/-imacros/evidence/width),
\* and strictly under C language mode.
SafetyNoUnverifiedAccept ==
  (readerVerdict = "accepted") =>
    ( /\ appliedState = "valid"
      /\ appliedChecker = appliedActiveChecker
      /\ appliedContext = "same"
      /\ appliedTvVersionOK
      /\ appliedTvStatus = "verified"
      /\ appliedLang = "c"
      /\ appliedActiveLang = "c"
      /\ appliedTvContext = appliedActiveTvContext )

====
