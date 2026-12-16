---- MODULE BundlePublish ----
EXTENDS Naturals, FiniteSets

(*
 * Model of atomic bundle publication and concurrent replay verification.
 * Models reader snapshot isolation: a reader reads a consistent snapshot of
 * the published bundle, verifies its integrity and checker binding, and only
 * accepts if the verified snapshot is valid and matches the active checker.
 *)

CONSTANTS
  Checkers \* e.g. {"v1", "v2"}

VARIABLES
  stagingState,       \* "empty" | "partial" | "complete"
  stagingChecker,     \* element of Checkers
  publishedState,     \* "none" | "valid" | "tampered"
  publishedChecker,   \* element of Checkers
  activeChecker,      \* element of Checkers
  snapshotState,      \* "none" | "valid" | "tampered"
  snapshotChecker,    \* element of Checkers
  readerVerdict       \* "idle" | "accepted" | "rejected"

vars == <<stagingState, stagingChecker, publishedState, publishedChecker,
          activeChecker, snapshotState, snapshotChecker, readerVerdict>>

Init ==
  /\ stagingState = "empty"
  /\ stagingChecker \in Checkers
  /\ publishedState = "none"
  /\ publishedChecker = stagingChecker
  /\ activeChecker = stagingChecker
  /\ snapshotState = "none"
  /\ snapshotChecker = stagingChecker
  /\ readerVerdict = "idle"

WritePartial ==
  /\ stagingState = "empty"
  /\ stagingState' = "partial"
  /\ stagingChecker' = activeChecker
  /\ UNCHANGED <<publishedState, publishedChecker, activeChecker,
                 snapshotState, snapshotChecker, readerVerdict>>

FinishStaging ==
  /\ stagingState = "partial"
  /\ stagingState' = "complete"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, activeChecker,
                 snapshotState, snapshotChecker, readerVerdict>>

CrashStaging ==
  /\ stagingState \in {"partial", "complete"}
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, publishedState, publishedChecker, activeChecker,
                 snapshotState, snapshotChecker, readerVerdict>>

AtomicPublish ==
  /\ stagingState = "complete"
  /\ publishedState' = "valid"
  /\ publishedChecker' = stagingChecker
  /\ stagingState' = "empty"
  /\ UNCHANGED <<stagingChecker, activeChecker, snapshotState, snapshotChecker, readerVerdict>>

TamperPublished ==
  /\ publishedState = "valid"
  /\ publishedState' = "tampered"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedChecker, activeChecker,
                 snapshotState, snapshotChecker, readerVerdict>>

UpgradeChecker ==
  /\ \E c \in Checkers : c # activeChecker /\ activeChecker' = c
  /\ readerVerdict' = "idle"
  /\ snapshotState' = "none"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker, snapshotChecker>>

\* Reader takes a snapshot of the published bundle and replays it against activeChecker.
ReplayAccept ==
  /\ publishedState = "valid"
  /\ publishedChecker = activeChecker
  /\ snapshotState' = publishedState
  /\ snapshotChecker' = publishedChecker
  /\ readerVerdict' = "accepted"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker, activeChecker>>

ReplayReject ==
  /\ (publishedState # "valid" \/ publishedChecker # activeChecker)
  /\ snapshotState' = publishedState
  /\ snapshotChecker' = publishedChecker
  /\ readerVerdict' = "rejected"
  /\ UNCHANGED <<stagingState, stagingChecker, publishedState, publishedChecker, activeChecker>>

Next ==
  \/ WritePartial
  \/ FinishStaging
  \/ CrashStaging
  \/ AtomicPublish
  \/ TamperPublished
  \/ UpgradeChecker
  \/ ReplayAccept
  \/ ReplayReject

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ stagingState \in {"empty", "partial", "complete"}
  /\ stagingChecker \in Checkers
  /\ publishedState \in {"none", "valid", "tampered"}
  /\ publishedChecker \in Checkers
  /\ activeChecker \in Checkers
  /\ snapshotState \in {"none", "valid", "tampered"}
  /\ snapshotChecker \in Checkers
  /\ readerVerdict \in {"idle", "accepted", "rejected"}

\* Core safety invariant: an accepted replay verdict ALWAYS corresponds to a
\* valid snapshot bound to the currently active checker (never partial, missing,
\* tampered, or stale-checker).
SafetyNoUnverifiedAccept ==
  (readerVerdict = "accepted") =>
    (snapshotState = "valid" /\ snapshotChecker = activeChecker)

====
