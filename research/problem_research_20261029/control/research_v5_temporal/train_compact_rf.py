import train_translation_rf as trainer
import argparse
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--short',action='store_true');ap.add_argument('--wv',action='store_true');ap.add_argument('--mode',choices=['repeat_current','eulerian','motion','translation'],required=True);a=ap.parse_args();assert not(a.short and a.wv)
    trainer.INPUT=trainer.b.HERE/('compact_wv_inputs_v1' if a.wv else 'compact_short_inputs_v1' if a.short else 'compact_inputs_v1')/a.mode
    trainer.OUT=trainer.b.HERE/('compact_wv_rf_v1' if a.wv else 'compact_short_rf_v1' if a.short else 'compact_rf_v1')/a.mode
    trainer.OUT.parent.mkdir(exist_ok=True)
    trainer.run()
