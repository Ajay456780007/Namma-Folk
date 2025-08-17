from keras.models import Sequential
from keras.src.layers import Conv2D,MaxPooling2D,Dense,Flatten
from keras.src.optimizers import Adam

model=Sequential()

model.add(Conv2D(filters=64,kernel_size=(3,3),activation="relu",input_shape=(50,50,3)))
model.add(MaxPooling2D(2))
model.add(Conv2D(filters=32,kerenel_size=(3,3),activation="relu"))
model.add(MaxPooling2D(2))
model.add(Flatten())
model.add(Dense(256,activation="relu"))
model.add(Dense(7,activation="softmax"))
model.compile(optimizer=Adam(learning_rate=0.001),loss="sparse_categorical_crossentropy")
