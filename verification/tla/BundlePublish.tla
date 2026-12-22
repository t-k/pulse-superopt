---- MODULE BundlePublish ----
EXTENDS Naturals, FiniteSets

(*
 * Multi-step model of atomic bundle publication, concurrent replay verification,
 * checker upgrades, and TU context binding (e.g. __INCLUDE_LEVEL__ drift).
 *
 * Unlike a single-step tautology, the reader executes a 3-step protocol:
 *   ReaderStartRead -> ReaderVerify -> ReaderApply
 * allowing TamperPublished and UpgradeChecker to interleave between steps.
 *
 * Fault-injection constants (all FALSE in the verified BundlePublish.cfg):
 *   AllowStaleApply     - skip active-checker recheck at Apply (TOCTOU on upgrade)
 *   AllowContextDrift   - skip TU context binding check (models cache c_code drift)
 *)

CONSTANTS
  Checkers,           \* e.g. {"v1", "v2"}
  AllowStaleApply,    \* BOOLEAN: TRUE injects stale-checker apply bug
  AllowContextDrift   \* BOOLEAN: TRUE injects TU context drift bug

VARIABLES
  stagingState,           \* "empty" | "partial" | "complete"
  stagingChecker,         \* element of Checkers
  publishedState,         \* "none" | "valid" | "tampered"
  publishedChecker,       \* element of Checkers
  publishedContext,       \* "same" | "drifted"
  activeChecker,          \* element of Checkers
  readerPhase,            \* "idle" | "verifying" | "verified"
  bufState,               \* "none" | "valid" | "tampered"
  bufChecker,             \* element of Checkers
  bufContext,             \* "same" | "drifted"
  readerVerdict,          \* "idle" | "accepted" | "rejected"
  appliedState,           \* "none" | "valid" | "tampered"
  appliedChecker,         \* element of Checkers
  appliedActiveChecker,   \* element of Checkers (activeChecker at Apply time)
  appliedContext          \* "same" | "drifted"

vars == <<stagingState, stagingChecker, publishedState, publishedChecker,
          publishedContext, activeChecker, readerPhase, bufState, bufChecker,
          bufContext, readerVerdict, appliedState, appliedChecker,
          appliedActiveChecker, appliedContext>>

Init ==
  /\ stagingState = "empty"
  /\ stagingChecker \in Checkers
  /\ publishedState = "none"
  /\ publishedChecker = stagingChecker
  /\ publishedContext = "same"
  /\ activeChecker = stagingChecker
  /\ readerPhase = "idle"
  /\ bufState = "none"
  /\ bufChecker = stagingChecker
  /\ bufContext = "same"
  /\ readerVerdict = "idle"
  /\ appliedState = "none"
  /\ appliedChecker = stagingChecker
  /\ appliedActiveChecker = stagingChecker
  /\ appliedContext = "same"

WritePartial ==
  /\ stagingState = "empty"
  /\ stagingState' = "partial"
  /\ stagingChecker' = activeChecker
  /\ UNCHANGED <<publishedState, publishedChecker, publishedContext, activeChecker,
                 readerPhase, bufState, bufChecker, bufContext, readerVerdict,
                 appliedState, appliedChecker, appliedActiveChecker, appliedContext>>

FinishStaging ==
  /\ stagingState = "partial"
  /\ stagingState' = "complete"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, publishedContext,
                 activeChecker, readerPhase, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

CrashStaging ==
  /\ stagingState \in {"partial", "complete"}
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, publishedContext,
                 activeChecker, readerPhase, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

AtomicPublish ==
  /\ stagingState = "complete"
  /\ publishedState' = "valid"
  /\ publishedChecker' = stagingChecker
  /\ publishedContext' = "same"
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, activeChecker, readerPhase, bufState, bufChecker,
                 bufContext, readerVerdict, appliedState, appliedChecker,
                 appliedActiveChecker, appliedContext>>

TamperPublished ==
  /\ publishedState = "valid"
  /\ publishedState' = "tampered"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedChecker, publishedContext,
                 activeChecker, readerPhase, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

\* Attacker crafts cache c_code whose semantics drift between replay and TU apply
\* (e.g. #if __INCLUDE_LEVEL__ > 0): bundle replay still sees "valid", but TU context drifts.
InjectContextDrift ==
  /\ publishedState = "valid"
  /\ publishedContext = "same"
  /\ publishedContext' = "drifted"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 activeChecker, readerPhase, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

UpgradeChecker ==
  /\ \E c \in Checkers : c # activeChecker /\ activeChecker' = c
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, readerPhase, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

\* Step 1: Reader snapshots published bundle into memory.
ReaderStartRead ==
  /\ readerPhase = "idle"
  /\ publishedState # "none"
  /\ readerPhase' = "verifying"
  /\ bufState' = publishedState
  /\ bufChecker' = publishedChecker
  /\ bufContext' = publishedContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, activeChecker, readerVerdict, appliedState,
                 appliedChecker, appliedActiveChecker, appliedContext>>

\* Step 2a: Reader verifies snapshot integrity and checker match.
ReaderVerifyPass ==
  /\ readerPhase = "verifying"
  /\ bufState = "valid"
  /\ bufChecker = activeChecker
  /\ readerPhase' = "verified"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, activeChecker, bufState, bufChecker, bufContext,
                 readerVerdict, appliedState, appliedChecker, appliedActiveChecker,
                 appliedContext>>

\* Step 2b: Reader rejects tampered or mismatched-checker snapshot.
ReaderVerifyFail ==
  /\ readerPhase = "verifying"
  /\ (bufState # "valid" \/ bufChecker # activeChecker)
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "rejected"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, activeChecker, bufState, bufChecker, bufContext,
                 appliedState, appliedChecker, appliedActiveChecker, appliedContext>>

\* Step 3a: Reader applies verified bundle after final commit guards.
ReaderApply ==
  /\ readerPhase = "verified"
  /\ (AllowStaleApply \/ bufChecker = activeChecker)
  /\ (AllowContextDrift \/ bufContext = "same")
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "accepted"
  /\ appliedState' = bufState
  /\ appliedChecker' = bufChecker
  /\ appliedActiveChecker' = activeChecker
  /\ appliedContext' = bufContext
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, activeChecker, bufState, bufChecker, bufContext>>

\* Step 3b: Reader aborts apply when checker upgraded or TU TV detects context drift.
ReaderApplyReject ==
  /\ readerPhase = "verified"
  /\ (bufChecker # activeChecker \/ bufContext # "same")
  /\ readerPhase' = "idle"
  /\ readerVerdict' = "rejected"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker,
                 publishedContext, activeChecker, bufState, bufChecker, bufContext,
                 appliedState, appliedChecker, appliedActiveChecker, appliedContext>>

Next ==
  \/ WritePartial
  \/ FinishStaging
  \/ CrashStaging
  \/ AtomicPublish
  \/ TamperPublished
  \/ InjectContextDrift
  \/ UpgradeChecker
  \/ ReaderStartRead
  \/ ReaderVerifyPass
  \/ ReaderVerifyFail
  \/ ReaderApply
  \/ ReaderApplyReject

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ stagingState \in {"empty", "partial", "complete"}
  /\ stagingChecker \in Checkers
  /\ publishedState \in {"none", "valid", "tampered"}
  /\ publishedChecker \in Checkers
  /\ publishedContext \in {"same", "drifted"}
  /\ activeChecker \in Checkers
  /\ readerPhase \in {"idle", "verifying", "verified"}
  /\ bufState \in {"none", "valid", "tampered"}
  /\ bufChecker \in Checkers
  /\ bufContext \in {"same", "drifted"}
  /\ readerVerdict \in {"idle", "accepted", "rejected"}
  /\ appliedState \in {"none", "valid", "tampered"}
  /\ appliedChecker \in Checkers
  /\ appliedActiveChecker \in Checkers
  /\ appliedContext \in {"same", "drifted"}

\* Core safety invariant: every accepted replacement was applied from a valid
\* snapshot matching the active checker at Apply time AND with no TU context drift.
SafetyNoUnverifiedAccept ==
  (readerVerdict = "accepted") =>
    ( /\ appliedState = "valid"
      /\ appliedChecker = appliedActiveChecker
      /\ appliedContext = "same" )

====
