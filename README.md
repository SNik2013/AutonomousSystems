# AutonomousSystems

Full RL training of Hunter-Evader algorithm. Goal is to add Genetic definition of both hunters and evaders and let the nature sort it out. 
RL is used to find who can survive long enough.

Installation (Windows):  
In Anaconda prompt:  
conda create -n <<environment name>> python=3.13  
conda activate <<environment name>>  
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130  
pip install -r requirements.txt  
pip install stable-baselines3[extra] << should probably be added to requirements.txt
  

# Start Training  

  ## Train with PPO (default, 1 million steps)  
  python train.py train  

  ## Train with more steps  
  python train.py train --timesteps 5000000  

  ## Train with SAC algorithm  
  python train.py train --algorithm SAC  

  ## Use more parallel environments (faster)  
  python train.py train --n-envs 8 --timesteps 2000000  

  ## Continue training from best_model  
  python train.py train --load models/PPO_20260125_120000/best_model.zip --timesteps 1000000  

  ## Continue from a checkpoint  
  python train.py train --load models/PPO_20260125_120000/checkpoint_500000_steps.zip --timesteps 2000000  

  ## Continue with more parallel envs  
  python train.py train --load models/PPO_20260125_120000/best_model.zip --timesteps 5000000 --n-envs 8  

# Monitor Training  

  ## View training progress with TensorBoard  
  tensorboard --logdir logs  

  Then open http://localhost:6006 in browser.  

# After Training  

  ## Watch the best model play  
  python play.py models/PPO_<timestamp>/best_model.zip  

  ## Evaluate model (runs 10 episodes, shows stats)  
  python train.py eval models/PPO_<timestamp>/best_model.zip  

  ## Evaluate without rendering  
  python train.py eval models/PPO_<timestamp>/best_model.zip --no-render --episodes 50  
  
