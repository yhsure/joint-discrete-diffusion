import JointDiscreteDiffusion
import Lean.Util.CollectAxioms

/-!
Check axiom dependencies of every declaration in `JointDiscreteDiffusion`,
including private and compiler-generated helpers. Only `propext`, `Classical.choice`, and
`Quot.sound` are permitted.
-/

open Lean Elab Command in
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let env ← getEnv
  let mut count : Nat := 0
  for (name, _) in env.constants.toList do
    if (`JointDiscreteDiffusion).isPrefixOf (privateToUserName name) then
      count := count + 1
      for ax in (← collectAxioms name) do
        unless allowed.contains ax do
          throwError "{name} depends on forbidden axiom {ax}"
  if count == 0 then
    throwError "No JointDiscreteDiffusion declarations were found"
  logInfo m!"Axiom audit passed for {count} declarations."
