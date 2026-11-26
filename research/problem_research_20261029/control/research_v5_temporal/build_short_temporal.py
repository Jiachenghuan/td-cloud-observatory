import build_temporal as b
b.OUT=b.HERE/'short_temporal_inputs_v1'
b.SOURCE=b.BASE/'execution/research_v5_short_temporal/passes'
b.OFFSETS=[-20,-10,0]
if __name__=='__main__':b.main()
