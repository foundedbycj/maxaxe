import pandas as pd
import numpy as np

class TrainTestSplit : # set up the splitter 


    def __init__ (self,X , y , test_size) : 
       
       
        self.X = X
        self.y = y
        self.test_size = test_size





    def split (self):  # to split up the train and test splits each

    
        X_df = pd.DataFrame(self.X)
        y_df = pd.DataFrame(self.y)
        
        split_index_X = int(len(X_df)*(1- self.test_size))
        split_index_y = int(len(X_df)*(1- self.test_size))
        
        X_train = X_df.iloc[:split_index_X]
        X_test = X_df.iloc[split_index_X:]

        y_train = y_df.iloc[:split_index_y]
        y_test = y_df.iloc[split_index_y:]

        return X_train,X_test,y_train,y_test
    

class min_max :


    def __init__ (self,X):


        self.X = X


    def normalise (self):

        self.X = pd.DataFrame(self.X)
        
        X_normalised = ( self.X - np.min(self.X))/(np.max(self.X)-np.min(self.X))

        return X_normalised

    

        





