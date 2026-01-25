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
  
This is how we start the training process and select algorithm.   
python .\train.py train --algorithm PPO --timesteps 1000000   

Always fun visualization:  
python train.py eval models\PPO_20260125_015725\final_model.zip --episodes 5    
 
View tensorboard - you want to see the training trend, helps you make some hard decisions:  
tensorboard --logdir .\logs\PPO_20260125_015725\  
