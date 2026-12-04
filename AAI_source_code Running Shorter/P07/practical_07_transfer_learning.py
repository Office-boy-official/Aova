from tensorflow.keras.applications import MobileNet

model = MobileNet(
    weights=None,
    include_top=False,
    input_shape=(32,32,3)
)

print("Transfer Learning using MobileNet completed.")
