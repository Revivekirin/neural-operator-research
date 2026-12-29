import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import tensorflow as tf, numpy as np, glob

for f in sorted(
    glob.glob(os.environ["AO_ROOT"] + "/datasets/rlds/*/*/*tfrecord-00000*")
):
    x = tf.train.Example.FromString(next(tf.compat.v1.io.tf_record_iterator(f)))
    print(f.split("/")[-1])
    for k, v in sorted(x.features.feature.items()):
        w = getattr(v, v.WhichOneof("kind")).value
        print(
            k,
            len(w),
            str(w[0])[:100] if "image" not in k else tf.io.decode_jpeg(w[0]).shape,
        )
