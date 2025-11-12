"""
PROJECT: Command Classification Neural Network

Build a neural network that understands astronaut commands.

Steps:
1. Load data from CSV
2. Convert text to numbers
3. Build a neural network
4. Train it to classify commands
5. Test it out


SETUP INSTRUCTIONS

1. Verify Python is installed:
python3 --version

2. Navigate to project directory:
cd path/to/project

3. Create virtual environment:
python3 -m venv venv
(Creates isolated Python environment in 'venv' folder)

4. Activate virtual environment:
Mac/WSL: source venv/bin/activate
Windows: venv\Scripts\activate
(You should see (venv) in your terminal)

5. Install dependencies:
pip install -r requirements.txt
(Installs PyTorch, pandas, scikit-learn, numpy)

6. Verify installation:
python -c "import torch, pandas, sklearn; print('Success')"

7. Run the project:
python neural_network_starter.py

8. Deactivate when done:
deactivate
"""


import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

print("=" * 60)
print("COMMAND CLASSIFICATION NEURAL NETWORK")
print("=" * 60)

# ============================================================
# PART 1: LOAD DATA
# ============================================================

print("\nPART 1: Loading data...")

data = pd.read_csv('commands.csv')

print(f"Loaded {len(data)} commands")
print(f"\nFirst 5 commands:")
print(data.head())
print(f"\nCommands per category:")
print(data['label'].value_counts())

# ============================================================
# PART 2: BUILD VOCABULARY
# ============================================================

print("\n" + "=" * 60)
print("PART 2: Building vocabulary...")

# Collect all unique words
all_words = []
for command in data['command']:
    words = command.lower().split()
    all_words.extend(words)

# Map each word to a unique index
vocabulary = {word: idx for idx, word in enumerate(set(all_words))}
vocab_size = len(vocabulary)

print(f"Vocabulary size: {vocab_size} words")

# ============================================================
# PART 3: CONVERT TEXT TO VECTORS
# ============================================================

print("\n" + "=" * 60)
print("PART 3: Converting text to numbers...")

def text_to_vector(text, vocabulary):
    """
    Convert text to a binary vector.
    Each position represents a word: 1 if present, 0 if not.
    """
    vector = torch.zeros(len(vocabulary))
    
    for word in text.lower().split():
        if word in vocabulary:
            vector[vocabulary[word]] = 1
    
    return vector

# Convert all commands and labels
X = []
y = []

label_to_number = {"MENU": 0, "STATUS": 1, "NAVIGATION": 2}
number_to_label = {0: "MENU", 1: "STATUS", 2: "NAVIGATION"}

for _, row in data.iterrows():
    vector = text_to_vector(row['command'], vocabulary)
    X.append(vector)
    y.append(label_to_number[row['label']])

X = torch.stack(X)
y = torch.tensor(y)

print(f"Converted {len(X)} commands to vectors")
print(f"Each vector has {X.shape[1]} numbers")

# ============================================================
# PART 4: SPLIT DATA
# ============================================================

print("\n" + "=" * 60)
print("PART 4: Splitting data...")

# Split into train (70%), validation (15%), test (15%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"Training set:   {len(X_train)} examples")
print(f"Validation set: {len(X_val)} examples")
print(f"Test set:       {len(X_test)} examples")

# ============================================================
# PART 5: BUILD NEURAL NETWORK
# ============================================================

print("\n" + "=" * 60)
print("PART 5: Building neural network...")

class CommandClassifier(nn.Module):
    """
    Two-layer neural network:
    Input -> Hidden Layer (32 neurons, ReLU) -> Output (3 classes)
    """
    
    def __init__(self, vocab_size, hidden_size, num_classes):
        super(CommandClassifier, self).__init__()
        
        self.layer1 = nn.Linear(vocab_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

model = CommandClassifier(
    vocab_size=vocab_size,
    hidden_size=32,
    num_classes=3
)

print(f"Model created")
print(f"\nArchitecture:")
print(model)

# ============================================================
# PART 6: TRAIN THE MODEL
# ============================================================

print("\n" + "=" * 60)
print("PART 6: Training...")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 50
batch_size = 16

print(f"\nTraining for {num_epochs} epochs")
print("Progress (each dot = 5 epochs):")

for epoch in range(num_epochs):
    model.train()
    
    # Process batches
    for i in range(0, len(X_train), batch_size):
        batch_X = X_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        
        # Forward pass
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Validation every 5 epochs
    if (epoch + 1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            _, predicted = torch.max(val_outputs, 1)
            accuracy = (predicted == y_val).sum().item() / len(y_val) * 100
            
        print(f".", end="", flush=True)

print("\n\nTraining complete")

# ============================================================
# PART 7: TEST THE MODEL
# ============================================================

print("\n" + "=" * 60)
print("PART 7: Testing...")

model.eval()
with torch.no_grad():
    test_outputs = model(X_test)
    _, predicted = torch.max(test_outputs, 1)
    
    correct = (predicted == y_test).sum().item()
    accuracy = correct / len(y_test) * 100
    
    print(f"Test Accuracy: {accuracy:.1f}%")
    print(f"Correct: {correct}/{len(y_test)}")

# ============================================================
# PART 8: TRY IT OUT
# ============================================================

print("\n" + "=" * 60)
print("PART 8: Testing commands")
print("=" * 60)

def predict_command(text, model, vocabulary, number_to_label):
    """Predict the category of a text command"""
    model.eval()
    with torch.no_grad():
        vector = text_to_vector(text, vocabulary).unsqueeze(0)
        output = model(vector)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_label = number_to_label[predicted.item()]
        confidence_percent = confidence.item() * 100
        
        return predicted_label, confidence_percent

# Test commands
test_commands = [
    "show vitals menu",
    "check oxygen levels",
    "navigate to waypoint",
    "open task list",
    "what is my heart rate",
    "go to coordinates"
]

print("\nPredictions:\n")
for cmd in test_commands:
    label, confidence = predict_command(cmd, model, vocabulary, number_to_label)
    print(f"'{cmd}'")
    print(f"  -> {label} ({confidence:.1f}% confident)\n")

# ============================================================
# YOUR TURN
# ============================================================

print("=" * 60)
print("Try your own commands:")
print("=" * 60)

# Add your test commands here
my_commands = [
    # "your command here",
]

if my_commands:
    for cmd in my_commands:
        label, confidence = predict_command(cmd, model, vocabulary, number_to_label)
        print(f"'{cmd}'")
        print(f"  -> {label} ({confidence:.1f}% confident)\n")

print("\n" + "=" * 60)
print("Complete")
print("=" * 60)

print("\nWhat you learned:")
print("  - Convert text to numbers (bag of words)")
print("  - Build a neural network (PyTorch)")
print("  - Train with backpropagation")
print("  - Evaluate accuracy")
print("  - Make predictions")

print("\nExperiment:")
print("  - Change hidden_size (line 149): try 64 instead of 32")
print("  - Change num_epochs (line 170): try 100 instead of 50")
print("  - Change learning rate (line 167): try 0.01 instead of 0.001")

# Save model
torch.save({
    'model_state': model.state_dict(),
    'vocabulary': vocabulary,
    'number_to_label': number_to_label
}, 'command_classifier.pt')

print("\nModel saved to 'command_classifier.pt'")