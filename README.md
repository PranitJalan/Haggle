# Haggle
## Dependicies
This model needs xgboost, lightgbm, catboost, sklearn numpy and pandas. Thats it

## How
- Version 1 : This is going to be a short one, because the version 1 is a simple XGBRegressor, but I will improve on it, I used Jupyter Notebook to make my life much much easier.
- Version 2 : It is a essemble of Catboost, LightGBM and Ridge and to blend them I used A Ridge again.
- Version 3 : This is the main one I shipped to haggle. It uses the essemble of Catboost, LightGBM and Ridge as usual but it blend in another LightGBM which is not a normal one. Pretrained models like TabPFN can be very good at predicting data but they take forever to run and train and under the 10 min constraints, that was not possible so I trained a TabPFN on the data (using TabPFN-client awesome service that provides free gpu) and then got its predictions on a test fold, now that was TabPFN predictions and I trained a LightGBM to mimic that predictions, Now you may ask - "Why does adding a model that is trained on inaccurate improve your assemble), well TabPFN makes very different kind of mistakes than LightGBM when trained on accurate data. By mimicing TabPFN, LightGBM makes the other kind of mistakes and when blending they cancel out each other. So the final model asks CatBoost, Ridge, LightGBM and a LightGBM mimicing tabpfn to predict the data and the final ridge model blends them together to output the final predictions onto predictions.py. NOTE : local_tab.numpy is essential to include since it contains the predictions LightGBM trains on to mimic tabpfn.

### How to run
- Download predict.py and local_tab.numpy thats it ignore everything else
- Put test.csv AND train.csv (the model is NOT pre-trained)
- download all the dependicies using pip
- download python
- run python predict.py
- enjoy the newly made predictions.py
