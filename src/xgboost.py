####################################################################################################################################################################################
####################################################################################################################################################################################
####################################################################################################################################################################################
import tensorflow as tf
import xgboost as xgb

import gc

####################################################################################################################################################################################
####################################################################################################################################################################################
####################################################################################################################################################################################
def create_dmatrix(XTrain, YTrain, XValid, YValid, XTeste, YTeste):
  #dtrain = xgb.QuantileDMatrix(XTrain, label=YTrain)
  #dvalid = xgb.QuantileDMatrix(XValid, label=YValid, ref=dtrain)
  #dteste = xgb.QuantileDMatrix(XTeste, label=YTeste, ref=dtrain)
  
  dtrain = xgb.DMatrix(XTrain, label=YTrain)
  dvalid = xgb.DMatrix(XValid, label=YValid)
  dteste = xgb.DMatrix(XTeste, label=YTeste)

  return dtrain, dvalid, dteste

####################################################################################################################################################################################
####################################################################################################################################################################################
####################################################################################################################################################################################
def run_xgboost(output_path, ml_model, nepochs, cuda, dtrain, dvalid):
  if   cuda == 'yes' : param = {"max_depth": 6, "gamma": 0, "eta": 0.05, "objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_bin": 256, "sampling_method": "gradient_based"}
  elif cuda == 'no'  : param = {"max_depth": 6, "gamma": 0, "eta": 0.05, "objective": "reg:squarederror"}
  else               : sys.exit('UNKNOWN CUDA')

  watchlist = [(dvalid, "eval"), (dtrain, "train")]

  earlystop = xgb.callback.EarlyStopping(rounds=20, metric_name='rmse', data_name='eval', save_best=True)

  history = xgb.train(param, dtrain, num_boost_round=nepochs, evals=watchlist, callbacks=[earlystop], verbose_eval=True)
  del dtrain, dvalid
  gc.collect()

  # Save Model Structure And Parameters
  with tf.device('/cpu:0'):
    history.save_model(f'{output_path}/a{ml_model}_save.ubj')

  return history
