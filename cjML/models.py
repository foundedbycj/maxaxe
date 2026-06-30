# this is for all the functions in forward pass
# import cost function






import numpy as np
import pandas as pd


class LinearPass (): # This class shall be used for building the Linear Regression model
                # For regular linear regression , keep output size = y.shape

    def __init__(self, X=None , y=None , output_size=None,lr=None, epoch=None):


        

        self.X = X 
        self.y = y
        self.output_size = output_size  # THE END DIMENSION OF YOUR WEIGHT MATRIX
        self.w = np.random.rand(self.X.shape[1],self.output_size)
        self.bias = np.zeros(self.output_size)
        self.lr = lr
        self.epoch = epoch
        """
        X : The input variable you have to give 
        y : The target label you have to give (ideally a 1d vector)
        output_size : Depends on how many outputs you want the model to have. Remember , len(output_size)=len(bias)

        """
    def fit (self):   # to mathematically pass out the first prediciton
        

        y_hat = (self.X @ self.w)+self.bias   # USING MATRIX MULTIPLICATION TO SHAPE UP THE PREDICTED VALUE
        return y_hat                          # RETURN THE PREDICTED VALUE
    
    def show (self):

        print (self.fit())   # to show the first prediction

    def weights(self): 

        print (self.w)    # to get the initial weights

    def bias (self):         

        print(self.bias)  # to get the inital bias/biases

    def error (self , criteria):   # to calculate the cost function/error of the first prediciton

        if criteria == "MSE" :  # Mean Square Error

            return np.mean((self.y - self.fit())**2)
        
        if criteria == "MAE" : # Mean Absolute Error

            return np.mean(np.abs(self.y - self.fit()))
        
        else :
            print("""No calculation , use 'MSE' or 'MAE' as criterion """) # NOTE : make sure that MSE and MAE are in capital letter


    def learn (self,iterations):  # to make sure the model learns from the errors calculated
        n = self.X.shape[0]

        n = self.X.shape[0]

        dw = (2 / n) * self.X.T @ (self.fit() - self.y)
        db = (2 / n) * np.sum(self.fit() - self.y)
       
        if self.lr is not None:  # If you have set up the learning rate while making the object of model

            for iteration in iterations:


                self.w = self.w - self.lr*dw

                self.bias = self.bias - self.bias*db


        if self.lr is None: # If you have not set up the learning_rate , it will automatically be considered as 0.01

            for iteration in iterations :

                self.w = self.w - 0.01*dw

                self.bias = self.bias - 0.01*dw

        return self.w ,self.bias
    
    def get_updates(self):
        
        
        print(f"the updated weights are {self.w}")


        print(f"the updated biases are {self.bias}")


    def predict(self,X,y):


        return X@self.w + self.bias
    


class Logistic_Regression(): # for logisitic regression

    def __init__ (self,X,y,output_size):


        self.X = X
        self.y = y
        self.output_size = output_size
          


    def fit (self):


        self.w = np.random.rand(self.X.shape[1],self.output_size)
        self.bias = np.zeros(self.output_size)
        z =  self.X@self.w +self.bias



        y_hat = 1/(1+np.exp(-z))
        epsilon = 1e-15
        y_hat = np.clip(y_hat,epsilon,1-epsilon)
        return y_hat
        

    def error(self):



        y_hat = self.fit()

        


        loss = -(self.y * np.log(y_hat) + (1 - self.y) * np.log(1 - y_hat))

        return np.mean(loss)    





        
    



    


            

            
        