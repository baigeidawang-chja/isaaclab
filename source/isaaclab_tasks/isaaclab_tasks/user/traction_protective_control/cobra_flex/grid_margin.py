"""4G-0-only simulation regression jobs; original span registry stays frozen."""
from dataclasses import replace
from .span_plan import Job


class MarginJob(Job):
    def __post_init__(self):
        if self.entry not in ("P01","P06","R2") or self.kind not in ("T","C","Odo","M3"):
            raise ValueError("Not a regression job")
        if (self.s,self.d)==(32,3):
            replace(self,s=0,d=0)
        elif (self.s,self.d) in [(0,0),(21,5),(35,3)]:
            super().__post_init__()
        else:
            raise ValueError("Outside margin study")
