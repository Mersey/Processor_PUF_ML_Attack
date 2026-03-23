import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
np.set_printoptions(edgeitems=30, linewidth=100000)

XORs = np.array([1])

def calc_features(challenges):

    temp = [np.prod(1 - 2 * challenges[i:, :], 0) for i in range(0,len(challenges))]
    features = np.concatenate((temp, np.ones((1, challenges.shape[1]))))
    features = (features + 1)/2
    return features



device = torch.device('cuda' if torch.cuda.is_available() else'cpu') #'cuda' if torch.cuda.is_available() else

# 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 900000

File_name = "C:/Users/40227910/CRO_PUF_git_repo/cro-puf/Python_scripts/Processor_PUF/Ran_CRPs_16k.csv"

Data = np.loadtxt(File_name, delimiter=",", skiprows=1)


# np.random.shuffle(Data)

print(Data)

number_of_CRPs = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 90000])
Results_file_name = "Results_PUF_processor.csv"
Max_Vals = np.empty_like(number_of_CRPs, dtype=float)
Final_training_error = np.empty_like(number_of_CRPs, dtype=float)

offset = 1000

for a in range(len(number_of_CRPs)):
    number_of_training_samples = number_of_CRPs[a]
    number_of_validation_samples = 10000

    print("Number of training CRPs:", number_of_training_samples)

    batch_size = 2000

    if number_of_training_samples < 100000:
        epochs = 500
    else:
        epochs = 100

    Response_length = 2

    Challenge_length = 64
    Feature_length = Challenge_length  #+ 1

    First_layer_size = 250
    Second_layer_size = 500
    Third_layer_size = 500
    Fouth_layer_size = 250
    fith_layer_size = 100

    data_train_raw = Data[:number_of_training_samples]
    data_test_raw  = Data[number_of_training_samples:(number_of_training_samples + number_of_validation_samples)]

    # challenges_train = data_train_raw[:, 0:Challenge_length]
    # features_train = calc_features(challenges_train.T)
    # data_train = torch.tensor(np.concatenate((features_train.T, np.array(data_train_raw[:,Challenge_length:])), axis=1))
    # # print(data_train)

    # challenges_test = data_test_raw[:, 0:Challenge_length]
    # features_test = calc_features(challenges_test.T)
    # data_test = torch.tensor(np.concatenate((features_test.T, np.array(data_test_raw[:,Challenge_length:])), axis=1))

    data_train = data_train_raw
    data_test  = data_test_raw

    from torch.utils.data import Dataset, DataLoader

    class TrainDataset(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return self.data.shape[0]
        def __getitem__(self, ind):
            x = self.data[ind][0:Feature_length]
            y = self.data[ind][Feature_length:]
            return x, y
    class TestDataset(TrainDataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return self.data.shape[0]
        def __getitem__(self, ind):
            x = self.data[ind][0:Feature_length]
            y = self.data[ind][Feature_length:]
            return x, y

    train_set = TrainDataset(data_train)
    test_set  = TestDataset(data_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

    print(device)

    class MLP(nn.Module):
        def __init__(self):
            super(MLP, self).__init__()
            self.mlp = nn.Sequential(
                nn.Linear(Feature_length, First_layer_size),
                nn.Tanh(),
                nn.Linear(First_layer_size, Second_layer_size),
                nn.Tanh(),
                nn.Linear(Second_layer_size, Third_layer_size),
                nn.Tanh(),
                nn.Linear(Third_layer_size, Fouth_layer_size),
                nn.Tanh(),
                # nn.Linear(Fouth_layer_size, fith_layer_size),
                # nn.ReLU(),
                nn.Linear(Fouth_layer_size, Response_length),
                nn.Sigmoid()
            )
        def forward(self, x):
            out = self.mlp(x)
            return out

    model = MLP().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    def compute_loss(y_hat, y):
        return nn.BCELoss()(y_hat, y)

    print(model)

    start_time = time.time()
    Loss_of_each_epoch = np.zeros(epochs)
    val_loss_each_epoch = np.zeros(epochs)
    Traing_error = np.zeros(epochs)

    model.train()
    for epoch in range(epochs):
        losses = []
        wrong = 0
        for batch_num, input_data in enumerate(train_loader):
            optimizer.zero_grad()
            x, y = input_data
            x = x.to(device).float()
            y = y.to(device)
            output = model(x)
            loss = compute_loss(output, y.float())
            loss.backward()
            losses.append(loss.item())
            optimizer.step()

            output = output
            out = torch.round(output)
            out = out.cpu().detach().numpy()
            Y = y.cpu().detach().numpy()
            out = out.astype(int)
            Y = Y.astype(int)

            temp = np.bitwise_xor(Y, out)
            wrong += np.count_nonzero(temp)

            #if batch_num % 40 == 0:
                #print('\tEpoch %d | Batch %d | Loss %6.4f' % (epoch, batch_num, loss.item()))

        Traing_error[epoch] = wrong / (number_of_training_samples * Response_length)

        with torch.no_grad():
            right = 0

            for batch_num, input_data in enumerate(test_loader):

                x, y = input_data
                x = x.to(device).float()
                Y = y.to(device)
                output = model(x)
                output = output
                out = torch.round(output)
                out = out.cpu().detach().numpy()
                Y = Y.cpu().detach().numpy()
                out = out.astype(int)
                Y = Y.astype(int)

                temp = np.bitwise_xor(Y, out)
                wrong = np.count_nonzero(temp)
                if batch_size <= (number_of_validation_samples):
                    right += ((batch_size * Response_length) - wrong)
                else:
                    right += ((number_of_validation_samples * Response_length) - wrong)

            Val = right / (number_of_validation_samples * Response_length)
        Loss_of_each_epoch[epoch] = sum(losses)/len(losses)
        val_loss_each_epoch[epoch] = Val

        print('Epoch %d  |  Loss: %6.4f' % (epoch, sum(losses)/len(losses)), " |  Val: %6.4f" % Val, " |  Best Val:", max(val_loss_each_epoch))

    end_time = time.time()

    print("Training Complete Time: %6.4f s" % (end_time - start_time))

    # fig, ax = plt.subplots()

    epochs_lin = range(epochs)

    # ax.plot(epochs_lin, Loss_of_each_epoch,  color = 'blue')
    # ax.plot(epochs_lin, val_loss_each_epoch, color = 'red')
    # ax.grid(True)
    # plt.ylim((0,1.1))
    # plt.yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    # ax.set_xlabel('Epochs')
    # ax.set_ylabel('Val')
    # plt.title(str(n)+'XOR Number of CPRs used:'+str(number_of_training_samples)+'- Max Val: ' + str(max(val_loss_each_epoch)))

    # plt.show()

    MAX_val = max(val_loss_each_epoch)

    Max_Vals[a] = MAX_val
    Final_training_error[a] = min(Traing_error)
    print("Traing_error:", min(Traing_error))

    Results = np.vstack((epochs_lin,Loss_of_each_epoch))
    Results = np.vstack((Results, val_loss_each_epoch))

    Results_df = pd.DataFrame(Results)

    if a == 0:
        Results_df.to_csv(Results_file_name, index=False)
    else:
        Results_df.to_csv(Results_file_name, mode='a', index=False, header=False)

print(Max_Vals)
print(Final_training_error)

fig, ax = plt.subplots()

epochs_lin = range(epochs)

ax.plot(number_of_CRPs ,Max_Vals, color='blue')
ax.grid(True)
plt.ylim((0, 1))
plt.yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

ax.set_xlabel('CRPs')
ax.set_ylabel('Val')
plt.title('Max Val: ' + str(max(val_loss_each_epoch)))

plt.show()


