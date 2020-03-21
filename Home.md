Python for Deep Learning

Module 1: Deep Learning programming – Lesson 1

1)	Adding more dense layers, so I have changed from 20 to 25 Neurons in my Dense Layer in the Hidden Layer.

my_first_nn = Sequential() # create model
my_first_nn.add(Dense(25, input_dim=8, activation='relu')) # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid')) # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100,initial_epoch=0)

 
  



2)	Loading the data set.
dataset = pd.read_csv("/content/drive/My Drive/Colab Notebooks/DL1/breastcancer.csv").values
from sklearn import preprocessing
pre_process = preprocessing.LabelEncoder()
pre_process.fit(dataset[:,1])

dataset[:,1] = pre_process.transform(dataset[:,1])
mapping = {'M': 1, 'B': 2}

 


3)	Using Standard Scalar Normalization

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
print (sc.fit(dataset))





4)	Using different optimizers

-	Using Adam optimizer
my_first_nn = Sequential() # create model
my_first_nn.add(Dense(50, input_dim=29, activation='relu')) # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid')) # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100,initial_epoch=0)

 

-	Using rmsprop optimizer 
my_first_nn = Sequential() # create model
my_first_nn.add(Dense(50, input_dim=29, activation='relu')) # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid')) # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['acc'])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100,initial_epoch=0)
 
