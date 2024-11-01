import torch
import torch.nn as nn


class KarenIntentClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, n_layers, hidden_size,num_classes ,bidirectional=True):
        super(KarenIntentClassifier, self).__init__()

        self.bidirectional = bidirectional

        # initialising Layers

        self.embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=n_layers, bidirectional=bidirectional, batch_first=True)
        if bidirectional:
            self.fc_layer = nn.Linear(hidden_size*2, num_classes)
        else:
            self.fc_layer = nn.Linear(hidden_size, num_classes)

        self.softmax_layer = nn.LogSoftmax(dim=1)

    def forward(self, x):

        x = self.embedding_layer(x)

        if self.bidirectional:
            output, (hidden_state, cell_state) = self.lstm(x)
            final_hidden_state = torch.cat((hidden_state[-1], hidden_state[-2]), dim=1)

        else:
            output, (hidden_state, cell_state) = self.lstm(x)

            final_hidden_state = hidden_state[-1]
        
        x = self.fc_layer(final_hidden_state)

        return x