"""
Offline RL Dataset 수집
60% Expert + 40% Random trajectories
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import pickle
import os
from tqdm import tqdm

class RandomPolicy:
    """Random policy for CartPole"""
    def __init__(self, action_space):
        self.action_space = action_space
    
    def predict(self, obs, deterministic=False):
        return self.action_space.sample(), None

def collect_trajectories(policy, env, n_episodes, policy_name="policy"):
    """
    정책으로 trajectories 수집
    
    Args:
        policy: 사용할 정책 (SB3 model 또는 RandomPolicy)
        env: gym environment
        n_episodes: 수집할 episode 수
        policy_name: 정책 이름 (출력용)
    
    Returns:
        trajectories: list of dicts
    """
    trajectories = []
    returns = []
    
    print(f"\n{policy_name} 데이터 수집 중...")
    
    for episode in tqdm(range(n_episodes), desc=policy_name):
        obs, info = env.reset()
        
        trajectory = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'next_observations': [],
            'terminals': []
        }
        
        done = False
        episode_reward = 0
        
        while not done:
            # 현재 state 저장
            trajectory['observations'].append(obs)
            
            # Action 선택
            action, _ = policy.predict(obs, deterministic=True)
            
            # Environment step
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Transition 저장
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            trajectory['next_observations'].append(next_obs)
            trajectory['terminals'].append(done)
            
            episode_reward += reward
            obs = next_obs
        
        # Numpy array로 변환
        trajectory['observations'] = np.array(trajectory['observations'])
        trajectory['actions'] = np.array(trajectory['actions'])
        trajectory['rewards'] = np.array(trajectory['rewards'])
        trajectory['next_observations'] = np.array(trajectory['next_observations'])
        trajectory['terminals'] = np.array(trajectory['terminals'])
        trajectory['return'] = episode_reward
        
        trajectories.append(trajectory)
        returns.append(episode_reward)
    
    print(f"  평균 Return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    print(f"  최소/최대: {np.min(returns):.0f} / {np.max(returns):.0f}")
    
    return trajectories, returns

def create_offline_dataset(
    expert_model_path,
    n_expert=600,
    n_random=400,
    save_path="data/offline_dataset.pkl",
    seed=42
):
    """
    Offline dataset 생성: 60% Expert + 40% Random
    
    Args:
        expert_model_path: expert policy 경로
        n_expert: expert episodes 수
        n_random: random episodes 수
        save_path: 저장 경로
        seed: random seed
    """
    # 디렉토리 생성
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Environment 생성
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    
    print("=" * 60)
    print("Offline Dataset 생성")
    print("=" * 60)
    print(f"Expert trajectories: {n_expert} ({n_expert/(n_expert+n_random)*100:.0f}%)")
    print(f"Random trajectories: {n_random} ({n_random/(n_expert+n_random)*100:.0f}%)")
    print(f"Total: {n_expert + n_random}")
    print("=" * 60)
    
    # Expert policy 로드
    print(f"\nExpert model 로드: {expert_model_path}")
    expert_policy = PPO.load(expert_model_path)
    
    # Expert trajectories 수집
    expert_trajs, expert_returns = collect_trajectories(
        expert_policy, 
        env, 
        n_expert, 
        "Expert"
    )
    
    # Random trajectories 수집
    random_policy = RandomPolicy(env.action_space)
    random_trajs, random_returns = collect_trajectories(
        random_policy, 
        env, 
        n_random, 
        "Random"
    )
    
    # 전체 dataset
    all_trajectories = expert_trajs + random_trajs
    all_returns = expert_returns + random_returns
    
    # Dataset 통계
    print("\n" + "=" * 60)
    print("Dataset 통계")
    print("=" * 60)
    print(f"전체 trajectories: {len(all_trajectories)}")
    print(f"전체 평균 Return: {np.mean(all_returns):.2f} ± {np.std(all_returns):.2f}")
    print(f"Return 범위: [{np.min(all_returns):.0f}, {np.max(all_returns):.0f}]")
    
    total_transitions = sum(len(traj['observations']) for traj in all_trajectories)
    print(f"전체 transitions: {total_transitions:,}")
    
    # Dataset 저장
    dataset = {
        'trajectories': all_trajectories,
        'returns': all_returns,
        'n_expert': n_expert,
        'n_random': n_random,
        'expert_returns': expert_returns,
        'random_returns': random_returns
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\nDataset 저장: {save_path}")
    print("=" * 60)
    
    env.close()
    return dataset

def visualize_dataset(dataset_path):
    """
    Dataset 시각화 및 분석
    """
    import matplotlib.pyplot as plt
    
    with open(dataset_path, 'rb') as f:
        dataset = pickle.load(f)
    
    returns = dataset['returns']
    expert_returns = dataset['expert_returns']
    random_returns = dataset['random_returns']
    
    # Return 분포 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(expert_returns, bins=30, alpha=0.7, label='Expert', color='green')
    axes[0].hist(random_returns, bins=30, alpha=0.7, label='Random', color='red')
    axes[0].axvline(np.mean(returns), color='blue', linestyle='--', 
                    label=f'Overall Mean: {np.mean(returns):.1f}')
    axes[0].set_xlabel('Return')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Return Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot([expert_returns, random_returns], 
                    labels=['Expert', 'Random'])
    axes[1].axhline(np.mean(returns), color='blue', linestyle='--', 
                   label=f'Overall Mean: {np.mean(returns):.1f}')
    axes[1].set_ylabel('Return')
    axes[1].set_title('Return Comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/dataset_visualization.png', dpi=150, bbox_inches='tight')
    print("\n시각화 저장: data/dataset_visualization.png")
    plt.show()

if __name__ == "__main__":
    # Expert model 경로 (train_expert.py에서 생성)
    expert_model_path = "models/expert_policy"
    
    # Dataset 생성
    dataset = create_offline_dataset(
        expert_model_path=expert_model_path,
        n_expert=600,
        n_random=400,
        save_path="data/offline_dataset.pkl"
    )
    
    # 시각화
    print("\nDataset 시각화할까요? (y/n)")
    response = input().strip().lower()
    if response == 'y':
        visualize_dataset("data/offline_dataset.pkl")