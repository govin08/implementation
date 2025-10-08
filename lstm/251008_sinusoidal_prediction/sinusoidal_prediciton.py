import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 시드 고정
np.random.seed(42)
torch.manual_seed(42)

# ========== 1. 데이터 생성 ==========
def generate_complex_sine_wave(length=5000):
    """여러 주기의 사인파를 섞어서 복잡한 패턴 생성"""
    t = np.linspace(0, 100, length)
    
    # 3개의 다른 주기를 가진 사인파 조합
    wave1 = np.sin(2 * np.pi * t / 10)  # 주기 10
    wave2 = 0.5 * np.sin(2 * np.pi * t / 23)  # 주기 23
    wave3 = 0.3 * np.sin(2 * np.pi * t / 7 + 1.5)  # 주기 7, 위상 이동
    
    combined = wave1 + wave2 + wave3
    
    # 약간의 노이즈 추가
    noise = np.random.normal(0, 0.1, length)
    combined = combined + noise
    
    return combined

# ========== 2. 데이터셋 클래스 ==========
class TimeSeriesDataset(Dataset):
    def __init__(self, data, input_len=50, output_len=10):
        self.data = data
        self.input_len = input_len
        self.output_len = output_len
        
    def __len__(self):
        return len(self.data) - self.input_len - self.output_len
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.input_len]
        y = self.data[idx + self.input_len:idx + self.input_len + self.output_len]
        return torch.FloatTensor(x).unsqueeze(-1), torch.FloatTensor(y)

# ========== 3. LSTM 모델 ==========
class LSTMPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_size=10, num_layers=2):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # LSTM 통과
        lstm_out, _ = self.lstm(x)
        # 마지막 timestep의 출력만 사용
        last_output = lstm_out[:, -1, :]
        # Fully connected layer로 예측
        prediction = self.fc(last_output)
        return prediction

# ========== 4. 학습 함수 ==========
def train_model(model, train_loader, epochs=50, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    losses = []
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}')
    
    return losses

# ========== 5. 예측 및 시각화 ==========
def predict_and_visualize(model, data, start_idx=4000, input_len=50, output_len=10):
    model.eval()
    
    with torch.no_grad():
        # 입력 데이터 준비
        x = torch.FloatTensor(data[start_idx:start_idx + input_len]).unsqueeze(0).unsqueeze(-1)
        prediction = model(x).squeeze().numpy()
        
        # 실제 값
        actual = data[start_idx + input_len:start_idx + input_len + output_len]
        
        # 시각화
        plt.figure(figsize=(15, 6))
        
        # 전체 컨텍스트
        plt.subplot(1, 2, 1)
        context_range = range(start_idx, start_idx + input_len)
        pred_range = range(start_idx + input_len, start_idx + input_len + output_len)
        
        plt.plot(context_range, data[start_idx:start_idx + input_len], 
                 label='Input (past 50 steps)', color='blue', linewidth=2)
        plt.plot(pred_range, actual, 
                 label='Actual future', color='green', linewidth=2, marker='o')
        plt.plot(pred_range, prediction, 
                 label='LSTM prediction', color='red', linewidth=2, marker='x', linestyle='--')
        plt.axvline(x=start_idx + input_len, color='gray', linestyle=':', linewidth=1)
        plt.legend()
        plt.title('LSTM Time Series Prediction')
        plt.xlabel('Time step')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)
        
        # 확대된 예측 부분
        plt.subplot(1, 2, 2)
        x_axis = range(output_len)
        plt.plot(x_axis, actual, label='Actual', color='green', linewidth=2, marker='o')
        plt.plot(x_axis, prediction, label='Predicted', color='red', linewidth=2, marker='x', linestyle='--')
        plt.legend()
        plt.title('Prediction Detail (next 10 steps)')
        plt.xlabel('Future step')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('lstm_prediction.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # 오차 계산
        mse = np.mean((prediction - actual) ** 2)
        mae = np.mean(np.abs(prediction - actual))
        print(f'\nPrediction Error:')
        print(f'MSE: {mse:.6f}')
        print(f'MAE: {mae:.6f}')

# ========== 6. 메인 실행 ==========
if __name__ == "__main__":
    
    # 데이터 생성
    print("\n1. 복합 사인파 데이터 생성 중...")
    data = generate_complex_sine_wave(5000)
    
    # 데이터셋 분할
    train_data = data[:4000]
    test_data = data[4000:]
    
    # 데이터로더 생성
    train_dataset = TimeSeriesDataset(train_data, input_len=50, output_len=10)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    print(f"   - 전체 데이터: {len(data)} 포인트")
    print(f"   - 학습 데이터: {len(train_data)} 포인트")
    print(f"   - 학습 샘플: {len(train_dataset)} 개")
    
    # 모델 생성
    print("\n2. LSTM 모델 초기화...")
    model = LSTMPredictor(input_size=1, hidden_size=64, output_size=10, num_layers=2)
    print(f"   - Input: 50 timesteps")
    print(f"   - Hidden: 64 units")
    print(f"   - Output: 10 timesteps")
    print(f"   - Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # 학습
    print("\n3. 모델 학습 중...")
    losses = train_model(model, train_loader, epochs=50, lr=0.001)
    
    # 학습 곡선
    plt.figure(figsize=(10, 4))
    plt.plot(losses, linewidth=2)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.grid(True, alpha=0.3)
    plt.savefig('training_loss.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 예측 및 시각화
    print("\n4. 테스트 데이터로 예측 중...")
    predict_and_visualize(model, data, start_idx=4000, input_len=50, output_len=10)
    
    print("\n" + "=" * 50)
    print("완료! LSTM이 복잡한 패턴을 학습했습니다.")
    print("=" * 50)