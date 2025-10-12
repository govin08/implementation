"""
Expert Policy 학습 for CartPole-v1
Stable-Baselines3의 PPO 사용
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os

def train_expert(
    total_timesteps=100000,
    eval_freq=5000,
    save_dir="models",
    verbose=1
):
    """
    Expert policy 학습
    
    Args:
        total_timesteps: 총 학습 스텝
        eval_freq: 평가 빈도
        save_dir: 모델 저장 디렉토리
        verbose: 출력 레벨
    """
    # 디렉토리 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # 환경 생성
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    
    print("=" * 60)
    print("CartPole Expert Policy 학습 시작")
    print("=" * 60)
    print(f"총 학습 스텝: {total_timesteps:,}")
    print(f"목표 성능: 500점 (CartPole-v1 max)")
    print(f"평가 주기: {eval_freq:,} 스텝마다")
    print("=" * 60)
    
    # PPO 모델 생성
    model = PPO(
        "MlpPolicy",
        env,
        verbose=verbose,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        seed=42
    )
    
    # 콜백 설정: 주기적으로 평가 및 저장
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=save_dir,
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
        n_eval_episodes=10,
        verbose=1
    )
    
    # 체크포인트 저장 (중간 정책들도 저장)
    checkpoint_callback = CheckpointCallback(
        save_freq=eval_freq,
        save_path=save_dir,
        name_prefix="checkpoint"
    )
    
    # 학습
    print("\n학습 중... (Ctrl+C로 중단 가능)\n")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback]
    )
    
    # 최종 모델 저장
    final_model_path = os.path.join(save_dir, "expert_policy")
    model.save(final_model_path)
    print(f"\n최종 모델 저장: {final_model_path}")
    
    # 최종 평가
    print("\n" + "=" * 60)
    print("최종 성능 평가")
    print("=" * 60)
    mean_reward, std_reward = evaluate_policy(
        model, 
        eval_env, 
        n_eval_episodes=20,
        deterministic=True
    )
    print(f"평균 Return: {mean_reward:.2f} ± {std_reward:.2f}")
    
    if mean_reward >= 450:
        print("✓ Expert 품질 달성! (450점 이상)")
    elif mean_reward >= 200:
        print("✓ 좋은 성능! (200점 이상)")
    else:
        print("⚠ 추가 학습 권장 (200점 미만)")
    
    print("=" * 60)
    
    env.close()
    eval_env.close()
    
    return final_model_path, mean_reward

def test_expert(model_path, n_episodes=5, render=True):
    """
    학습된 expert 테스트 (시각화)
    
    Args:
        model_path: 모델 경로
        n_episodes: 테스트 에피소드 수
        render: 렌더링 여부
    """
    model = PPO.load(model_path)
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    
    print(f"\nExpert 테스트 ({n_episodes} episodes)")
    print("-" * 40)
    
    episode_rewards = []
    for episode in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: {episode_reward:.0f}점 ({steps} steps)")
    
    print("-" * 40)
    print(f"평균: {np.mean(episode_rewards):.2f}점")
    print(f"표준편차: {np.std(episode_rewards):.2f}")
    
    env.close()
    return episode_rewards

if __name__ == "__main__":
    # Expert 학습
    model_path, performance = train_expert(
        total_timesteps=50000,
        eval_freq=5000,
        save_dir="models"
    )
    
    # 학습된 expert 테스트 (시각화)
    print("\n학습 완료! 테스트 해볼까요? (y/n)")
    response = input().strip().lower()
    if response == 'y':
        test_expert(model_path, n_episodes=3, render=True)