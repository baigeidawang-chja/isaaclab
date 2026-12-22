"""Read-only USD schema audit with Kit's existing USD libraries, without a simulation context."""
from campaign import MODELS,ROOT,sha,store
from pxr import Usd,UsdPhysics

stage=Usd.Stage.Open(str(MODELS["asset"]))
shapes={}
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        row={key:prim.GetAttribute(key).Get() for key in
             ("axis","radius","height","physxCollision:contactOffset","physxCollision:restOffset")}
        row.update(geometry=prim.GetTypeName(),matrix=str(prim.GetAttribute("xformOp:scale").Get()))
        shapes[str(prim.GetPath())]=row
assert sum(s["axis"]=="Y" and s["geometry"]=="Cylinder" for s in shapes.values())==4
store(ROOT/"collision_shapes.json",dict(sha256=sha(MODELS["asset"]),collision=shapes))
