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
    

class KarenIntentClassifierSelfAttention(nn.Module):
    def __init__(self, vocab_size, embedding_dim, n_layers, hidden_size,num_classes):
        super(KarenIntentClassifierSelfAttention, self).__init__()

        self.embedding_dim = embedding_dim

        self.key_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))   # Key matrix weight initialisation (seq len X embedding dim)
        self.query_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim)) # query matrix initialisation (seq len X embedding dim)
        self.value_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim)) # value matrix initialisation (seq len X embedding dim)

        # there wont be any need for LSTM Layer.

        self.softmax_layer = nn.LogSoftmax(dim=1)
        self.fc_layer = nn.Linear(self.embedding_dim, num_classes)
        self.embedding_layer = nn.Embedding(vocab_size, embedding_dim)


    def forward(self, x):

        x = self.embedding_layer(x)

        batch_size = x.shape[0]

        # Getting Key, Query and Value Matrix for each of x

        key_matrix = torch.bmm(x, self.key_W.unsqueeze(0).expand(batch_size, -1, -1))
        query_matrix = torch.bmm(x, self.query_W.unsqueeze(0).expand(batch_size, -1, -1))
        value_matrix = torch.bmm(x, self.value_W.unsqueeze(0).expand(batch_size, -1, -1))

        # Attention mechanism will be implemented here.

        attention_score = torch.bmm(key_matrix, query_matrix.transpose(1,2)) / self.embedding_dim**2

        attention_weights = self.softmax_layer(attention_score)

        context_vector = torch.bmm(attention_weights, value_matrix)

        pooled_output = context_vector.mean(dim=1)

        x = self.fc_layer(pooled_output)

        return x