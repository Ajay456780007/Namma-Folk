from Sub_Functions.Read_data import Preprocessing

DB=["CKPLUS","FER2013","MaskedDFER"]

for i in range(len(DB)):

    Preprocessing(DB[i])