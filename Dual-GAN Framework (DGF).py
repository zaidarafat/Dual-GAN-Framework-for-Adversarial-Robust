import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Configuration & Automatic Path Finding
# ==========================================
CONFIG = {
    'lr': 0.0002,
    'batch_size': 256,
    'latent_dim': 100,
    'n_classes': 5,
    'lambda_gp': 10,   
    'epsilon': 0.1,    
    'epochs_agan': 100,
    'epochs_clf_pre': 50,
    'epochs_joint': 100,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# Automatically find the directory where THIS script is saved
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(SCRIPT_DIR, "KDDTrain+.txt")
TEST_PATH = os.path.join(SCRIPT_DIR, "KDDTest+.txt")

print(f"Executing on: {CONFIG['device']}")
print(f"Looking for data in: {SCRIPT_DIR}")

# ==========================================
# 2. Real Data Loader (NSL-KDD) - FIXED
# ==========================================

def load_real_nsl_kdd(train_path, test_path):
    col_names = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot",
                "num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations",
                "num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count",
                "serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
                "srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
                "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
                "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"\n!!! ERROR !!!")
        print(f"Files not found in: {SCRIPT_DIR}")
        print(f"Make sure 'KDDTrain+.txt' and 'KDDTest+.txt' are inside that folder.")
        exit()

    # FIX 1: set low_memory=False
    train_df = pd.read_csv(train_path, names=col_names, low_memory=False)
    test_df = pd.read_csv(test_path, names=col_names, low_memory=False)

    # FIX 2: Check header
    if str(train_df.iloc[0, 0]) == 'duration':
        print("Header detected in Training Set. Removing...")
        train_df = train_df.iloc[1:].reset_index(drop=True)
    if str(test_df.iloc[0, 0]) == 'duration':
        print("Header detected in Test Set. Removing...")
        test_df = test_df.iloc[1:].reset_index(drop=True)

    # Label Mapping
    attack_map = {
        'normal': 0,
        'neptune': 1, 'back': 1, 'land': 1, 'pod': 1, 'smurf': 1, 'teardrop': 1, 'mailbomb': 1, 'apache2': 1, 'processtable': 1, 'udpstorm': 1,
        'ipsweep': 2, 'mscan': 2, 'nmap': 2, 'portsweep': 2, 'saint': 2, 'satan': 2,
        'ftp_write': 3, 'guess_passwd': 3, 'imap': 3, 'multihop': 3, 'phf': 3, 'spy': 3, 'warezclient': 3, 'warezmaster': 3, 'sendmail': 3, 'named': 3, 'snmpgetattack': 3, 'snmpguess': 3, 'xlock': 3, 'xsnoop': 3, 'httptunnel': 3, 'worm': 3,
        'buffer_overflow': 4, 'loadmodule': 4, 'perl': 4, 'rootkit': 4, 'sqlattack': 4, 'xterm': 4, 'ps': 4
    }

    train_df['label'] = train_df['label'].map(lambda x: attack_map.get(str(x), 4)) 
    test_df['label'] = test_df['label'].map(lambda x: attack_map.get(str(x), 4))

    for col in ['protocol_type', 'service', 'flag']:
        le = LabelEncoder()
        train_df[col] = train_df[col].astype(str)
        test_df[col] = test_df[col].astype(str)
        full_col = pd.concat([train_df[col], test_df[col]])
        le.fit(full_col)
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])

    X_train = train_df.drop(['label', 'difficulty'], axis=1)
    y_train = train_df['label'].values.astype(int)
    X_test = test_df.drop(['label', 'difficulty'], axis=1)
    y_test = test_df['label'].values.astype(int)

    # FIX 3: Force numeric
    X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0).values
    X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0).values

    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test

# ==========================================
# 3. Model Architectures
# ==========================================

class Generator_A(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.label_emb = nn.Embedding(CONFIG['n_classes'], CONFIG['n_classes'])
        self.model = nn.Sequential(
            nn.Linear(CONFIG['latent_dim'] + CONFIG['n_classes'], 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, n_feat),
            nn.Tanh()
        )
    def forward(self, z, labels):
        return self.model(torch.cat((self.label_emb(labels), z), -1))

class Critic_A(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.label_emb = nn.Embedding(CONFIG['n_classes'], CONFIG['n_classes'])
        self.model = nn.Sequential(
            nn.Linear(n_feat + CONFIG['n_classes'], 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )
    def forward(self, x, labels):
        return self.model(torch.cat((x, self.label_emb(labels)), -1))

class Generator_Adv(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, 128), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(128, n_feat), nn.Tanh())
    def forward(self, x):
        return self.dec(self.enc(x)) * CONFIG['epsilon']

class Discriminator_Adv(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(n_feat, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1), nn.Sigmoid())
    def forward(self, x): return self.model(x)

class Classifier(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(n_feat, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, CONFIG['n_classes'])
        )
    def forward(self, x): return self.model(x)

# ==========================================
# 4. Training Utilities
# ==========================================

def compute_gp(critic, real, fake, labels):
    alpha = torch.rand(real.size(0), 1).to(CONFIG['device'])
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_int = critic(interpolates, labels)
    fake_grad = torch.ones(d_int.shape).to(CONFIG['device'])
    gradients = torch.autograd.grad(outputs=d_int, inputs=interpolates, grad_outputs=fake_grad, create_graph=True, retain_graph=True)[0]
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

def get_loader(X, y):
    ds = TensorDataset(torch.FloatTensor(X).to(CONFIG['device']), torch.LongTensor(y).to(CONFIG['device']))
    return DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True)

# ==========================================
# 5. Visualization Utilities
# ==========================================

def plot_training_history(history):
    plt.figure(figsize=(12, 5))
    
    # Plot GAN Loss
    plt.subplot(1, 2, 1)
    plt.plot(history['d_loss'], label='Discriminator Loss')
    plt.title('A-GAN Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Plot Joint Training Loss
    plt.subplot(1, 2, 2)
    plt.plot(history['joint_loss'], label='Joint Classifier Loss', color='orange')
    plt.title('Joint Adversarial Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def plot_results(clean_acc, adv_acc, clean_fnr, adv_fnr, cm_clean, cm_adv):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Bar Chart: Accuracy
    sns.barplot(x=['Clean', 'Adversarial'], y=[clean_acc, adv_acc], ax=axes[0, 0], palette=['green', 'red'])
    axes[0, 0].set_title('Accuracy Comparison')
    axes[0, 0].set_ylabel('Accuracy (%)')
    for p in axes[0, 0].patches:
        axes[0, 0].annotate(f'{p.get_height():.2f}%', (p.get_x() + p.get_width() / 2., p.get_height()), 
                            ha = 'center', va = 'center', xytext = (0, 10), textcoords = 'offset points')

    # 2. Bar Chart: False Negative Rate
    sns.barplot(x=['Clean', 'Adversarial'], y=[clean_fnr, adv_fnr], ax=axes[0, 1], palette=['green', 'red'])
    axes[0, 1].set_title('False Negative Rate (Lower is Better)')
    axes[0, 1].set_ylabel('FNR (%)')
    for p in axes[0, 1].patches:
        axes[0, 1].annotate(f'{p.get_height():.2f}%', (p.get_x() + p.get_width() / 2., p.get_height()), 
                            ha = 'center', va = 'center', xytext = (0, 10), textcoords = 'offset points')

    # 3. Confusion Matrix: Clean
    sns.heatmap(cm_clean, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
    axes[1, 0].set_title('Confusion Matrix (Clean)')
    axes[1, 0].set_ylabel('Actual')
    axes[1, 0].set_xlabel('Predicted')

    # 4. Confusion Matrix: Adversarial
    sns.heatmap(cm_adv, annot=True, fmt='d', cmap='Reds', ax=axes[1, 1])
    axes[1, 1].set_title('Confusion Matrix (Adversarial)')
    axes[1, 1].set_ylabel('Actual')
    axes[1, 1].set_xlabel('Predicted')

    plt.tight_layout()
    plt.show()

# ==========================================
# 6. Training Pipeline
# ==========================================

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_real_nsl_kdd(TRAIN_PATH, TEST_PATH)
    n_feat = X_train.shape[1]
    train_loader = get_loader(X_train, y_train)

    gen_a = Generator_A(n_feat).to(CONFIG['device'])
    crit_a = Critic_A(n_feat).to(CONFIG['device'])
    gen_adv = Generator_Adv(n_feat).to(CONFIG['device'])
    disc_adv = Discriminator_Adv(n_feat).to(CONFIG['device'])
    clf = Classifier(n_feat).to(CONFIG['device'])

    opt_ca = optim.Adam(crit_a.parameters(), lr=CONFIG['lr'], betas=(0.5, 0.9))
    opt_ga = optim.Adam(gen_a.parameters(), lr=CONFIG['lr'], betas=(0.5, 0.9))
    opt_clf = optim.Adam(clf.parameters(), lr=CONFIG['lr'])
    opt_g_adv = optim.Adam(gen_adv.parameters(), lr=CONFIG['lr'])
    opt_d_adv = optim.Adam(disc_adv.parameters(), lr=CONFIG['lr'])

    # Track History
    history = {'d_loss': [], 'joint_loss': []}

    print("\n--- Stage 1: A-GAN (Augmentation) ---")
    for epoch in range(CONFIG['epochs_agan']):
        epoch_d_loss = 0
        for i, (imgs, labels) in enumerate(train_loader):
            z = torch.randn(imgs.shape[0], CONFIG['latent_dim']).to(CONFIG['device'])
            fake = gen_a(z, labels).detach()
            loss_d = -torch.mean(crit_a(imgs, labels)) + torch.mean(crit_a(fake, labels)) + CONFIG['lambda_gp'] * compute_gp(crit_a, imgs, fake, labels)
            opt_ca.zero_grad(); loss_d.backward(); opt_ca.step()
            epoch_d_loss += loss_d.item()
            
            if i % 5 == 0:
                z = torch.randn(imgs.shape[0], CONFIG['latent_dim']).to(CONFIG['device'])
                loss_g = -torch.mean(crit_a(gen_a(z, labels), labels))
                opt_ga.zero_grad(); loss_g.backward(); opt_ga.step()
        
        history['d_loss'].append(epoch_d_loss / len(train_loader))
        if epoch % 20 == 0: print(f"A-GAN Epoch {epoch} | D Loss: {history['d_loss'][-1]:.3f}")

    # Augmentation Step
    z_aug = torch.randn(5000, CONFIG['latent_dim']).to(CONFIG['device'])
    l_aug = torch.randint(1, 5, (5000,)).to(CONFIG['device'])
    X_aug = torch.cat([torch.FloatTensor(X_train).to(CONFIG['device']), gen_a(z_aug, l_aug).detach()])
    y_aug = torch.cat([torch.LongTensor(y_train).to(CONFIG['device']), l_aug])
    aug_loader = DataLoader(TensorDataset(X_aug, y_aug), batch_size=CONFIG['batch_size'], shuffle=True)

    print("\n--- Stage 2: Classifier Pre-training ---")
    for epoch in range(CONFIG['epochs_clf_pre']):
        for imgs, labels in aug_loader:
            loss = F.cross_entropy(clf(imgs), labels)
            opt_clf.zero_grad(); loss.backward(); opt_clf.step()

    print("\n--- Stage 3: Joint Adversarial Training ---")
    for epoch in range(CONFIG['epochs_joint']):
        epoch_loss = 0
        for imgs, labels in aug_loader:
            mask = labels > 0
            if mask.sum() == 0: continue
            att_imgs, att_labels = imgs[mask], labels[mask]
            
            adv_imgs = att_imgs + gen_adv(att_imgs)
            loss_adv = F.cross_entropy(clf(adv_imgs), torch.zeros_like(att_labels)) 
            opt_g_adv.zero_grad(); loss_adv.backward(); opt_g_adv.step()
            
            d_loss = F.binary_cross_entropy(disc_adv(att_imgs), torch.ones(att_imgs.size(0), 1).to(CONFIG['device'])) + \
                    F.binary_cross_entropy(disc_adv(adv_imgs.detach()), torch.zeros(adv_imgs.size(0), 1).to(CONFIG['device']))
            opt_d_adv.zero_grad(); d_loss.backward(); opt_d_adv.step()

            loss_robust = F.cross_entropy(clf(imgs), labels) + F.cross_entropy(clf(adv_imgs.detach()), att_labels)
            opt_clf.zero_grad(); loss_robust.backward(); opt_clf.step()
            epoch_loss += loss_robust.item()
        
        history['joint_loss'].append(epoch_loss / len(aug_loader))
        if epoch % 20 == 0: print(f"Joint Epoch {epoch} | Loss: {history['joint_loss'][-1]:.3f}")

    # Evaluation & Visualization
    def eval_model(loader, attacker=None):
        clf.eval(); preds, actuals = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                if attacker:
                    mask = labels > 0
                    if mask.sum() > 0: imgs[mask] += attacker(imgs[mask])
                _, p = torch.max(clf(imgs), 1)
                preds.extend(p.cpu().numpy()); actuals.extend(labels.cpu().numpy())
        
        cm = confusion_matrix(actuals, preds)
        # Avoid division by zero
        if cm.shape[0] > 1:
            fnr = 100 * cm[1:, 0].sum() / cm[1:, :].sum()
        else:
            fnr = 0.0
        acc = accuracy_score(actuals, preds) * 100
        return acc, fnr, cm

    test_loader = get_loader(X_test, y_test)
    
    print("\n--- Generating Results ---")
    acc_clean, fnr_clean, cm_clean = eval_model(test_loader)
    acc_adv, fnr_adv, cm_adv = eval_model(test_loader, gen_adv)
    
    print(f"Clean Acc: {acc_clean:.2f}% | Adv Acc: {acc_adv:.2f}%")
    print(f"Clean FNR: {fnr_clean:.2f}% | Adv FNR: {fnr_adv:.2f}%")

    print("Displaying plots...")
    plot_training_history(history)
    plot_results(acc_clean, acc_adv, fnr_clean, fnr_adv, cm_clean, cm_adv)