FROM tensorflow/tensorflow:2.17.0-gpu
COPY data/cifar-10-batches-py /data/cifar-10-batches-py
COPY train_tf.py /opt/kpi/train_tf.py
ENTRYPOINT ["python3", "/opt/kpi/train_tf.py"]
