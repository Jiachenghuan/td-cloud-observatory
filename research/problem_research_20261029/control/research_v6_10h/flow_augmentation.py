"""D4 component transformation for pooled optical-flow statistics."""
def components(x,k,flip,channels=46):
 y=x.clone();source,sign=[([0,1],[1,1]),([1,0],[1,-1]),([0,1],[-1,-1]),([1,0],[-1,1])][k];sign=list(sign)
 if flip:sign[0]*=-1
 for pair in [(27,28),(37,38)]:
  for target in range(2):
   dst=pair[target];src=pair[source[target]];s=sign[target]
   y[:,dst]=s*x[:,src];y[:,channels+dst]=x[:,channels+src]
   y[:,2*channels+dst]=x[:,2*channels+src] if s==1 else -x[:,3*channels+src]
   y[:,3*channels+dst]=x[:,3*channels+src] if s==1 else -x[:,2*channels+src]
 return y
