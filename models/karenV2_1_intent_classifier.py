import torch
import torch.nn as nn

# Defining Variables.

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
    def __init__(self, vocab_size, embedding_dim,num_classes):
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
    
class KarenIntentClassifierMultiHeadAttention(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_classes, num_heads):
        super(KarenIntentClassifierMultiHeadAttention, self).__init__()
        
        # things that i need ?
        # 1. num heads
        # 2. Define weight matrix for q, k, w
        # reshape them according to number of heads.
        # Perform attention on each of the heads.
        # concatenate the results.
        # Get results.

        embedding_dim = int(embedding_dim)  # Ensure it's an integer
        num_heads = int(num_heads)   

        assert (embedding_dim % num_heads == 0), "Embedding dimension must be divisible by the number of heads"

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = self.embedding_dim // num_heads

        # Initialising K, Q and V weights.

        self.K_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))
        self.Q_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))
        self.V_W = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))

        # Output Projection Layer 
        self.projection_layer = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fc_layer = nn.Linear(self.embedding_dim, num_classes)
        self.embedding_layer = nn.Embedding(vocab_size, embedding_dim)


    def forward(self, x):

        x = self.embedding_layer(x)

        batch_size = x.shape[0]
        seq_len = x.shape[1]

        """
        initial shape of K_w = (embd, embd)
        after unsqueeze
        1, 32, embedding_dim, embedding_dim
        """

        K = torch.bmm(x, self.K_W.unsqueeze(0).expand(batch_size, -1, -1))
        Q = torch.bmm(x, self.Q_W.unsqueeze(0).expand(batch_size, -1, -1))
        V = torch.bmm(x, self.V_W.unsqueeze(0).expand(batch_size, -1, -1))

        # Final shape of each matrix (batch_size, sequence_len, embedding_dim)

        # Reshaping to separate heads

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2) # Try directly writing shape as (batch_size, self.num_heads, seq_len, self.head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1,2)

        # Getting attention score

        attn_score = torch.matmul(Q, K.transpose(-2,-1)) / (self.head_dim**0.5)
        attn_weight = torch.softmax(attn_score, dim=-1) # Normalize over sequence length.
        attn_output = torch.matmul(attn_weight, V) # (batch_size, num_heads, seq_len, head_dim)

        # Concatenate heads and project back to the original embedding layer.
        attn_output = attn_output.transpose(1,2).contiguous().view(batch_size, seq_len, self.embedding_dim)
        attn_output = self.projection_layer(attn_output)

        pooled_output = attn_output.mean(dim=1)

        output = self.fc_layer(pooled_output)
        return output