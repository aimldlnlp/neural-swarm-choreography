"""Deterministic classical reference schedules shared by all controllers."""
from dataclasses import dataclass
import numpy as np

from hive.config import WorldConfig
from hive.formations import formation,assign_targets,validate_targets,make_transition


@dataclass(frozen=True)
class ReferencePlan:
    initial: np.ndarray
    transitions: tuple
    initial_assignment: np.ndarray
    transition_assignments: tuple
    dynamic: bool

    def reference(self,t: float):
        if not self.dynamic or t < 10:
            return self.initial.copy(),np.zeros_like(self.initial)
        if t < 50:
            k=min(int((t-10)//10),3)
            return self.transitions[k].reference(t-(10+k*10))
        elapsed=t-50; a=min(elapsed/2,1); omega=.1
        if elapsed<=2:
            angle=omega*2*(2.5*a**4-3*a**5+a**6)
            velocity=omega*(10*a**3-15*a**4+6*a**5)
        else:
            angle=omega*(elapsed-1);velocity=omega
        base=self.transitions[-1].end
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        target=base@rotation.T
        return target,velocity*np.column_stack((-target[:,1],target[:,0]))


def make_plan(config: WorldConfig, positions: np.ndarray, family: str='ring', dynamic: bool=False) -> ReferencePlan:
    slots=formation(family,config.agent_count)
    validate_targets(slots,config)
    initial_assignment=assign_targets(positions,slots)
    start=slots[initial_assignment]
    initial=start.copy(); transitions=[]; mappings=[]
    if dynamic:
        if family=='ring':
            sequence=('spiral','ellipse','grid','ring')
        elif family in ('flower','infinity','double_spiral'):
            pool=('flower','infinity','double_spiral')
            index=pool.index(family)
            sequence=(pool[(index+1)%3],pool[(index+2)%3],family,pool[(index+1)%3])
        else:
            raise ValueError('unsupported dynamic starting family')
        for next_family in sequence:
            end=formation(next_family,config.agent_count);validate_targets(end,config)
            assignment=assign_targets(start,end);end=end[assignment]
            transitions.append(make_transition(start,end,10.,config));mappings.append(assignment)
            start=end
        if np.max(np.linalg.norm(start,axis=1))+config.agent_radius_m+config.target_clearance_m>config.arena_size_m/2:
            raise ValueError('rotation wall clearance violated')
    return ReferencePlan(initial,tuple(transitions),initial_assignment,tuple(mappings),dynamic)
