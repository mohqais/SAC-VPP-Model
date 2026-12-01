# -*- coding: utf-8 -*-
"""
Robust Multi-Agent VPP Optimization using Soft Actor-Critic (SAC)
with Uncertainty Handling and Ensemble Methods
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
from collections import deque, namedtuple
import random
import warnings
import mpl_axes_aligner

warnings.filterwarnings('ignore')
set_matplotlib_formats('svg')

# Prioritized Experience Replay
class PrioritizedReplayMemory:
    """Prioritized Experience Replay for better sample efficiency"""
    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.memory = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        
    def push(self, transition):
        max_priority = self.priorities.max() if self.memory else 1.0
        
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory[self.pos] = transition
            
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity
        
    def sample(self, batch_size):
        if len(self.memory) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.pos]
            
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(len(self.memory), batch_size, p=probabilities)
        samples = [self.memory[idx] for idx in indices]
        
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        
        # Compute importance sampling weights
        total = len(self.memory)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        return samples, indices, weights
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            
    def __len__(self):
        return len(self.memory)

# SAC Actor Network
class GaussianPolicy(nn.Module):
    """Gaussian policy for continuous action space with reparameterization trick"""
    def __init__(self, state_dim, action_dim, hidden_dim=256, log_std_min=-20, log_std_max=2):
        super(GaussianPolicy, self).__init__()
        
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
            
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        return mean, log_std
    
    def sample(self, state, deterministic=False):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        
        if deterministic:
            action = torch.tanh(mean)
            log_prob = None
        else:
            normal = Normal(mean, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t)
            
            # Enforcing action bounds
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(1, keepdim=True)
            
        return action, log_prob

# SAC Critic Network (Q-Network)
class QNetwork(nn.Module):
    """Soft Q-Network for value estimation"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(QNetwork, self).__init__()
        
        # Q1 architecture
        self.q1_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_out = nn.Linear(hidden_dim, 1)
        
        # Q2 architecture
        self.q2_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_out = nn.Linear(hidden_dim, 1)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
            
    def forward(self, state, action):
        xu = torch.cat([state, action], 1)
        
        # Q1
        x1 = F.relu(self.q1_fc1(xu))
        x1 = F.relu(self.q1_fc2(x1))
        x1 = F.relu(self.q1_fc3(x1))
        q1 = self.q1_out(x1)
        
        # Q2
        x2 = F.relu(self.q2_fc1(xu))
        x2 = F.relu(self.q2_fc2(x2))
        x2 = F.relu(self.q2_fc3(x2))
        q2 = self.q2_out(x2)
        
        return q1, q2

class MultiAgentSAC:
    """Multi-Agent Soft Actor-Critic with Uncertainty Estimation"""
    def __init__(self, state_dim, action_dim, num_agents=4, device='cuda'):
        self.device = device
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Hyperparameters
        self.gamma = 0.99
        self.tau = 0.005
        self.alpha = 0.2  # Entropy temperature
        self.lr = 3e-4
        self.target_update_interval = 1
        self.automatic_entropy_tuning = True
        
        # Create ensemble of agents for uncertainty estimation
        self.agents = []
        for _ in range(num_agents):
            agent = {
                'policy': GaussianPolicy(state_dim, action_dim).to(device),
                'critic': QNetwork(state_dim, action_dim).to(device),
                'critic_target': QNetwork(state_dim, action_dim).to(device),
                'policy_optimizer': None,
                'critic_optimizer': None,
                'alpha': self.alpha
            }
            
            # Initialize target network
            agent['critic_target'].load_state_dict(agent['critic'].state_dict())
            
            # Optimizers
            agent['policy_optimizer'] = optim.Adam(agent['policy'].parameters(), lr=self.lr)
            agent['critic_optimizer'] = optim.Adam(agent['critic'].parameters(), lr=self.lr)
            
            # Automatic entropy tuning
            if self.automatic_entropy_tuning:
                agent['target_entropy'] = -torch.prod(torch.Tensor([action_dim]).to(device)).item()
                agent['log_alpha'] = torch.zeros(1, requires_grad=True, device=device)
                agent['alpha_optimizer'] = optim.Adam([agent['log_alpha']], lr=self.lr)
            
            self.agents.append(agent)
            
    def select_action(self, state, agent_idx=0, deterministic=False):
        """Select action with uncertainty-aware voting"""
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        
        if deterministic:
            # Use ensemble voting for deterministic action
            actions = []
            for agent in self.agents:
                action, _ = agent['policy'].sample(state, deterministic=True)
                actions.append(action.cpu().detach().numpy()[0])
            
            # Return mean action from ensemble
            return np.mean(actions, axis=0)
        else:
            # Use specified agent with exploration
            action, _ = self.agents[agent_idx]['policy'].sample(state, deterministic=False)
            return action.cpu().detach().numpy()[0]
    
    def get_uncertainty(self, state):
        """Estimate uncertainty using ensemble disagreement"""
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        
        actions = []
        for agent in self.agents:
            action, _ = agent['policy'].sample(state, deterministic=True)
            actions.append(action.cpu().detach().numpy()[0])
        
        actions = np.array(actions)
        uncertainty = np.std(actions, axis=0)
        
        return uncertainty
    
    def update(self, memory, batch_size, agent_idx):
        """Update agent parameters using SAC algorithm"""
        if len(memory) < batch_size:
            return None, None, None
        
        agent = self.agents[agent_idx]
        
        # Sample from prioritized replay
        batch, indices, weights = memory.sample(batch_size)
        
        # Handle None next_states for terminal states
        state_batch = torch.FloatTensor(np.array([t[0] for t in batch])).to(self.device)
        action_batch = torch.FloatTensor(np.array([t[1] for t in batch])).to(self.device)
        reward_batch = torch.FloatTensor(np.array([t[2] for t in batch])).to(self.device).unsqueeze(1)
        done_batch = torch.FloatTensor(np.array([t[4] for t in batch])).to(self.device).unsqueeze(1)
        weights = torch.FloatTensor(weights).to(self.device).unsqueeze(1)
        
        # Create next_state_batch, replacing None with zeros
        next_states = []
        for t in batch:
            if t[3] is None:
                next_states.append(np.zeros(self.state_dim))
            else:
                next_states.append(t[3])
        next_state_batch = torch.FloatTensor(np.array(next_states)).to(self.device)
        
        with torch.no_grad():
            next_action, next_log_prob = agent['policy'].sample(next_state_batch)
            q1_next, q2_next = agent['critic_target'](next_state_batch, next_action)
            min_q_next = torch.min(q1_next, q2_next) - agent['alpha'] * next_log_prob
            target_q = reward_batch + (1 - done_batch) * self.gamma * min_q_next
        
        # Critic update
        q1, q2 = agent['critic'](state_batch, action_batch)
        q1_loss = (weights * F.mse_loss(q1, target_q, reduction='none')).mean()
        q2_loss = (weights * F.mse_loss(q2, target_q, reduction='none')).mean()
        critic_loss = q1_loss + q2_loss
        
        agent['critic_optimizer'].zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent['critic'].parameters(), 1.0)
        agent['critic_optimizer'].step()
        
        # Update priorities
        with torch.no_grad():
            td_errors = torch.abs(q1 - target_q).cpu().numpy()
        memory.update_priorities(indices, td_errors.flatten() + 1e-6)
        
        # Actor update
        new_action, log_prob = agent['policy'].sample(state_batch)
        q1_new, q2_new = agent['critic'](state_batch, new_action)
        min_q_new = torch.min(q1_new, q2_new)
        
        policy_loss = (agent['alpha'] * log_prob - min_q_new).mean()
        
        agent['policy_optimizer'].zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent['policy'].parameters(), 1.0)
        agent['policy_optimizer'].step()
        
        # Alpha (entropy) update
        alpha_loss = None
        if self.automatic_entropy_tuning:
            alpha_loss = -(agent['log_alpha'] * (log_prob + agent['target_entropy']).detach()).mean()
            
            agent['alpha_optimizer'].zero_grad()
            alpha_loss.backward()
            agent['alpha_optimizer'].step()
            
            agent['alpha'] = agent['log_alpha'].exp().item()
        
        # Soft update of target network
        for target_param, param in zip(agent['critic_target'].parameters(), agent['critic'].parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return critic_loss.item(), policy_loss.item(), alpha_loss.item() if alpha_loss else None

class RobustVPPOptimRL:
    """Robust VPP Optimization with Multi-Agent SAC"""
    def __init__(self, data_path=''):
        # Create IEEE 33 bus network
        self.net = pn.case33bw()
        self.net.load.drop(self.net.load.index, inplace=True)
        
        self.add_distributed_components()
        
        # Simulation Parameters
        self.time_steps = 48
        self.num_buses = 32
        
        # Load data
        #self._load_data2(data_path) # for 1984 data
        self._load_data(data_path) # for 992 data
        
        # Voltage regression parameters
        self.a = -0.020984347051544037
        self.b = 0.9927578927346081
        self.c=0.011426743409387824
        self.d=0.014671331917322767
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Multi-Agent SAC setup
        # State: [time, price, load, pv, wind, bat_soc, ev_soc, ev_avail, uncertainty_estimate]
        self.state_dim = 8+1
        # Action: [battery_action, ev_action] continuous in [-1, 1]
        self.action_dim = 2
        self.num_agents = 4  # Ensemble of 4 agents
        
        self.sac = MultiAgentSAC(self.state_dim, self.action_dim, self.num_agents, self.device)
        self.memory = PrioritizedReplayMemory(capacity=100000)
        
        # Training parameters
        self.batch_size = 256
        self.updates_per_step = 1
        
    def _load_data2(self,data_path):
        self.num_evs_bus=62
        """Load all required data files and duplicate them"""
        self.grid_prices = pd.read_csv(f'{data_path}Agile prices 30min.csv', 
                                      index_col=0).to_numpy()
        self.P_load = pd.read_csv(f'{data_path}Equiv real power at buses.csv', 
                                index_col=0).to_numpy()*2
        self.Q_load = pd.read_csv(f'{data_path}Equiv reactive power at buses.csv', 
                                 index_col=0).to_numpy()*2
        self.PV = pd.read_csv(f'{data_path}Equiv PVs at buses.csv', 
                             index_col=0).to_numpy()*2
        self.wind=pd.read_csv('Wind power 22-01.csv',index_col=0).to_numpy()
        
        self.AvailEV = pd.read_csv(f'{data_path}Availabe EVs 30min.csv', index_col=0)
        self.EV_data = pd.read_csv(f'{data_path}EV data.csv', index_col=0)
        self.soc_EV = self.EV_data.loc['soc_init'].astype(float).to_numpy().reshape(self.num_buses,31)
        self.soc_EV =np.concatenate((self.soc_EV,self.soc_EV),axis=1)
        self.capacity_EV = self.EV_data.loc['Capacity'].astype(float).to_numpy().reshape(self.num_buses,31)
        self.capacity_EV=np.concatenate((self.capacity_EV,self.capacity_EV),axis=1)
        self.EV_drive=self.EV_data.loc['consume'].astype(float).to_numpy().reshape(self.num_buses,31)
        self.EV_drive=np.concatenate((self.EV_drive,self.EV_drive),axis=1)
        self.dist=self.EV_data.loc['Distance'].astype(float).to_numpy().reshape(self.num_buses,31)/2
        self.dist=np.concatenate((self.dist,self.dist),axis=1)
        self.Energy_EV = self.soc_EV * self.capacity_EV
        self.Bat_dat = pd.read_csv(f'{data_path}Batteries Data.csv', index_col=0)
        self.capacity_Bat = self.Bat_dat.loc['Capacity'].to_numpy().reshape(self.num_buses,31)
        self.capacity_Bat=np.concatenate((self.capacity_Bat,self.capacity_Bat), axis=1)
        self.soc_Bat = self.Bat_dat.loc['soc_init'].to_numpy().reshape(self.num_buses,31)
        self.soc_Bat=np.concatenate(( self.soc_Bat, self.soc_Bat),axis=1)
        self.Bat_max = self.Bat_dat.loc['Max_charge'].to_numpy().reshape(self.num_buses,31)
        self.Bat_max=np.concatenate((self.Bat_max,self.Bat_max), axis=1)
        self.Energy_Bat = self.soc_Bat * self.capacity_Bat
        
        self._reset_environment()
        
    def _load_data(self, data_path):
        """Load all required data files"""
        self.num_evs_bus=31
        self.grid_prices = pd.read_csv(f'{data_path}Agile prices 30min.csv', 
                                      index_col=0).to_numpy()
        self.P_load = pd.read_csv(f'{data_path}Equiv real power at buses.csv', 
                                index_col=0).to_numpy()
        self.Q_load = pd.read_csv(f'{data_path}Equiv reactive power at buses.csv', 
                                 index_col=0).to_numpy()
        self.PV = pd.read_csv(f'{data_path}Equiv PVs at buses.csv', 
                             index_col=0).to_numpy()
        self.wind=pd.read_csv('Wind power 22-01.csv',index_col=0).to_numpy()
        
        self.AvailEV = pd.read_csv(f'{data_path}Availabe EVs 30min.csv', index_col=0)
        self.EV_data = pd.read_csv(f'{data_path}EV data.csv', index_col=0)
        self.soc_EV = self.EV_data.loc['soc_init'].astype(float).to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.capacity_EV = self.EV_data.loc['Capacity'].astype(float).to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.Energy_EV = self.soc_EV * self.capacity_EV
        self.EV_drive=self.EV_data.loc['consume'].astype(float).to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.dist=self.EV_data.loc['Distance'].astype(float).to_numpy().reshape(self.num_buses,self.num_evs_bus)/2

        self.Bat_dat = pd.read_csv(f'{data_path}Batteries Data.csv', index_col=0)
        self.capacity_Bat = self.Bat_dat.loc['Capacity'].to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.soc_Bat = self.Bat_dat.loc['soc_init'].to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.Bat_max = self.Bat_dat.loc['Max_charge'].to_numpy().reshape(self.num_buses,self.num_evs_bus)
        self.Energy_Bat = self.soc_Bat * self.capacity_Bat
        
        self._reset_environment()
        
    def _reset_environment(self):
        """Reset environment state"""
        self.E_B = self.Energy_Bat.copy()
        self.E_ev = self.Energy_EV.copy()
        self.prev_grid_power = 0
        self.price_down = 0
        self.price_up = 0
        self.prev_soc_ev = np.mean(self.E_ev / self.capacity_EV)
        self.prev_soc_bat = np.mean(self.E_B / self.capacity_Bat)
        
    def add_distributed_components(self):
        """Add wind, loads, batteries, EVs and PV to each bus"""
        pp.create_sgen(self.net, bus=5, p_mw=0, name=f'Wind')
        for bus in range(1, 33):
            pp.create_load(self.net, bus=bus, p_mw=0, name=f'Load{bus}')
            pp.create_storage(self.net, bus=bus, p_mw=0, max_e_mwh=1, name=f'B{bus}')
            pp.create_storage(self.net, bus=bus, p_mw=0, max_e_mwh=1, name=f'EV{bus}')
            pp.create_sgen(self.net, bus=bus, p_mw=0, name=f'PV{bus}')
    
    def add_uncertainty(self, values, noise_level=0.05):
        """Add Gaussian noise for domain randomization"""
        noise = np.random.normal(0, noise_level, values.shape)
        return values * (1 + noise)
    def test_data(self,data_path):
        self.P_load = pd.read_csv(f'{data_path}Load power with noise.csv', 
                                index_col=0).to_numpy()*1.5
        self.Q_load = pd.read_csv(f'{data_path}Load reactive power with noise.csv', 
                                 index_col=0).to_numpy()*1.2
        self.PV = pd.read_csv(f'{data_path}PV power with noise.csv', 
                             index_col=0).to_numpy()*0.7
        self.wind=pd.read_csv('wind power with noise.csv',index_col=0).to_numpy()
    def update_energy(self, t, Nd, Energy, storage='Bat'):
        """Update energy storage levels"""
        if storage == 'Bat':
            Available = np.ones((self.num_buses,self.num_evs_bus))
            Pch_max = self.Bat_max.copy()
            Capacity = self.capacity_Bat.copy()
        elif storage == 'EV':
            Available = self.AvailEV.iloc[t].to_numpy().reshape(self.num_buses,31).copy()
            if self.num_evs_bus>31:
                Available=np.concatenate((Available,Available),axis=1)
            Pch_max = 7 * Available
            Capacity = self.capacity_EV.copy()
        
        charge_on = (Available > 0) & (Nd > 0)
        disch_on = (Available > 0) & (Nd < 0)
        Pch = np.zeros((self.num_buses,self.num_evs_bus))
        Pdch = np.zeros((self.num_buses,self.num_evs_bus))
        
        Pch[charge_on] = np.minimum(np.abs(Nd[charge_on]) * Pch_max[charge_on],
                                  (Capacity[charge_on] > Energy[charge_on]) *
                                  (Capacity[charge_on] - Energy[charge_on]) / (0.5 * 0.95))
        
        Pdch[disch_on] = np.minimum(np.abs(Nd[disch_on]) * Pch_max[disch_on],
                                   (0.1 * Capacity[disch_on] < Energy[disch_on]) *
                                   (Energy[disch_on] - 0.1 * Capacity[disch_on]) / (0.5 / 0.95))
        
        Energy += Pch * 0.5 * 0.95 - Pdch * 0.5 / 0.95
        Pout = (Pch - Pdch).sum(axis=1)
        
        return Pout, Energy
    
    def power_flow(self, t, EV_dispatch, battery_dispatch, process='Optimization', add_noise=False):
        """Run power flow simulation"""
        net = deepcopy(self.net)
        
        # Add uncertainty during training
        if add_noise:
            net.load.p_mw = self.add_uncertainty(self.P_load[t].copy())
            net.load.q_mvar = self.add_uncertainty(self.Q_load[t].copy())
            for bus in range(32):
                net.sgen.p_mw[net.sgen['name']==f'PV{bus+1}']=self.add_uncertainty(self.PV[t,bus].copy())
            net.sgen.p_mw[net.sgen['name']=='Wind']=self.add_uncertainty(self.wind[t,1].copy())
        else:
            net.load.p_mw = self.P_load[t].copy()
            net.load.q_mvar = self.Q_load[t].copy()
            for bus in range(32):
                net.sgen.p_mw[net.sgen['name']==f'PV{bus+1}']=self.PV[t,bus].copy()
            net.sgen.p_mw[net.sgen['name']=='Wind']=self.wind[t,1].copy()
        
        Pb, self.E_B = self.update_energy(t, battery_dispatch, self.E_B, storage='Bat')
        Pev, self.E_ev = self.update_energy(t, EV_dispatch, self.E_ev, storage='EV')
        
        if process == 'Optimization':
            bus_net_loads = net.load.p_mw - self.PV[t] + Pb/1000 + Pev/1000
            Pgrid = bus_net_loads.sum() - self.wind[t,1]
            Pgrid += self.c * Pgrid**2 + self.d
            min_bus_voltage = self.a * Pgrid + self.b
            return Pgrid, min_bus_voltage
            
        elif process == 'validation':
            net.storage.p_mw[net.storage.name.isin([f'B{bus}' for bus in range(1, 33)])] = Pb/1000
            net.storage.p_mw[net.storage.name.isin([f'EV{bus}' for bus in range(1, 33)])] = Pev/1000
            self.soc_day_Bat[t+1]=self.E_B/self.capacity_Bat
            self.soc_day_ev[t+1]=self.E_ev/self.capacity_EV
            self.Energy_day_Bat[t+1]=np.mean(self.E_B.copy()/self.capacity_Bat)
            self.Energy_Bat_std[t+1]=np.std(self.E_B.copy()/self.capacity_Bat)
            self.Energy_day_ev[t+1]=np.mean(self.E_ev.copy()/self.capacity_EV)
            self.Energy_ev_std[t+1]=np.std(self.E_ev.copy()/self.capacity_EV)
            self.P_Bat_day[t] = Pb.copy()
            self.P_day_ev[t] = Pev.copy()
            
            pp.runpp(net, numba=False, calculate_voltage_angles=False)
            return net
    
    def get_state(self, t, prev_uncertainty=0):
        """Construct state with uncertainty awareness"""
        norm_time = t / self.time_steps
        norm_price = self.grid_prices[t,0] / np.max(self.grid_prices[:,0])
        
        total_load = np.sum(self.P_load[t])
        max_load = np.max(np.sum(self.P_load, axis=1))
        norm_load = total_load / max_load
        
        total_pv = np.sum(self.PV[t])
        max_pv = np.max(np.sum(self.PV, axis=1))
        norm_pv = total_pv / max_pv if max_pv > 0 else 0
        
        avg_bat_soc = np.sum(self.E_B) / np.sum(self.capacity_Bat)
        avg_ev_energy = np.sum(self.E_ev)
        avg_ev_capacity = np.sum(self.capacity_EV)
        avg_ev_soc = avg_ev_energy / avg_ev_capacity if avg_ev_capacity > 0 else 0
        
        Available = self.AvailEV.iloc[t].to_numpy().reshape(self.num_buses,31).copy()
        if self.num_evs_bus>31:
            Available=np.concatenate((Available,Available),axis=1)
        ev_availability = np.sum(Available) / (self.num_buses*self.num_evs_bus)
        
        return np.array([norm_time, norm_price, norm_load, norm_pv, self.wind[t,1],
                        avg_bat_soc, avg_ev_soc, ev_availability, prev_uncertainty])
    
    def calculate_reward(self, t, grid_power, min_voltage):
        """Enhanced reward function with robustness considerations"""
        
        if grid_power >= 0:
            cost = grid_power * 1000 * (self.grid_prices[t,0]/100) * 0.5
        else:
            cost = grid_power * 1000 * (self.grid_prices[t,1]/100) * 0.5
        cost_reward = -cost / 20
        
        # Voltage constraint
        voltage_penalty = 0
        if min_voltage < 0.94:
            voltage_penalty = -(250 * (0.94 - min_voltage))**2
        elif min_voltage > 1.1:
            voltage_penalty = -(100 * (min_voltage - 1.1))**2
        else:
            voltage_penalty += (5 * (1 - min_voltage))**2
        
        # SOC management
        soc_reward = 0
        avg_ev_soc = np.mean(self.E_ev / self.capacity_EV)
        avg_bat_soc = np.mean(self.E_B / self.capacity_Bat)
        
        if t <= 20 and avg_ev_soc <= 0.85:
            soc_reward += 100 * avg_ev_soc
        
        # Power smoothing
        smooth_reward = (1 - abs(grid_power - self.prev_grid_power)) * 10
        
        # Price-aware charging
        c35 = np.percentile(self.grid_prices[:,0], 35)
        c85 = np.percentile(self.grid_prices[:,0], 85)
        c = self.grid_prices[t,0]
        net_load = np.sum(self.P_load[t]) - np.sum(self.PV[t])
        
        if net_load < 0:
            soc_reward += 50 * avg_bat_soc
            smooth_reward -= 10 * (grid_power)**2
        elif c < c35:
            smooth_reward += 10 * np.sign(grid_power)
        elif c > c85:
            smooth_reward -= 50 * np.sign(grid_power)
        
        # Track price changes
        if t > 0:
            ch_price = c - self.grid_prices[t-1,0]
            ch_ev_soc = avg_ev_soc - self.prev_soc_ev
            ch_bat_soc = avg_bat_soc - self.prev_soc_bat
            self.prev_soc_ev = avg_ev_soc
            self.prev_soc_bat = avg_bat_soc
            
            if ch_price < 0:
                self.price_down += 1
                self.price_up = 0
            if self.price_down > 5 or c < c35:
                soc_reward += 2000 * ch_ev_soc
            if ch_price > 0:
                self.price_up += 1
                self.price_down = 0
            if (self.price_up >= 5 and c > c35) or avg_ev_soc < 0.8:
                soc_reward -= 500 * ch_bat_soc
        
        return cost_reward + voltage_penalty + soc_reward + smooth_reward
    
    def priority(self,a,t):
        ev_dispatch=np.zeros(self.num_buses* self.num_evs_bus)
        SOC=self.E_ev / self.capacity_EV
        soc_all = SOC.flatten()
        sorted_indices = np.argsort(soc_all)
        Available = self.AvailEV.iloc[t].to_numpy().reshape(self.num_buses,31).copy()
        if self.num_evs_bus>31:
            Available=np.concatenate((Available,Available),axis=1)
        n_ev=round(abs(a)*Available.sum())
        if a>0:
            top_indices = sorted_indices[:n_ev]
            ev_dispatch[top_indices]=1 
        elif a<0:
            top_indices = sorted_indices[-n_ev:]
            ev_dispatch[top_indices]=-1
        return ev_dispatch.reshape(self.num_buses,self.num_evs_bus)
            
    def train(self, num_episodes=300, save_interval=50):
        """Train multi-agent SAC with robustness"""
        print("Starting Robust Multi-Agent SAC training...")
        best_reward = float('-inf')
        episode_rewards = []
        self.test_data(data_path='')
        for episode in range(num_episodes):
            self._reset_environment()
            total_reward = 0
            prev_uncertainty = 0
            
            # Randomly select which agent to train this episode
            agent_idx = episode % self.num_agents
            
            for t in range(self.time_steps):
                state = self.get_state(t, prev_uncertainty)
                
                # Select action with exploration
                action = self.sac.select_action(state, agent_idx, deterministic=False)
                
                # Clip actions to valid range
                action = np.clip(action, -1, 1)
                
                # Convert to dispatch
                battery_dispatch = np.ones((self.num_buses, self.num_bat_bus)) * action[0]
                ev_dispatch =self.priority(action[1],t) 
                #ev_dispatch=np.ones((self.num_buses, self.num_evs_bus)) * action[1] #without Priority
                
                if t == 22:
                    self.E_ev -= self.EV_drive*self.dist*(1/0.8)
                if t == 30:
                    self.E_ev -= self.EV_drive*self.dist*(1/0.8)
                # Execute with domain randomization
                add_noise = (episode % 5 == 0)  # Add noise every 5th episode
                grid_power, min_voltage = self.power_flow(t, ev_dispatch, battery_dispatch, 
                                                          process='Optimization', add_noise=add_noise)
                
                # Calculate reward
                reward = self.calculate_reward(t, grid_power, min_voltage)
                total_reward += reward
                
                # Get next state and uncertainty estimate
                if t < self.time_steps - 1:
                    uncertainty = self.sac.get_uncertainty(state)
                    prev_uncertainty = np.mean(uncertainty)
                    next_state = self.get_state(t + 1, prev_uncertainty)
                    done = False
                else:
                    next_state = None
                    done = True
                
                # Store transition
                self.memory.push((state, action, reward, next_state, done))
                
                # Update policy
                for _ in range(self.updates_per_step):
                    losses = self.sac.update(self.memory, self.batch_size, agent_idx)
                
                self.prev_grid_power = grid_power
            
            episode_rewards.append(total_reward)
            
            # Save best model
            if total_reward > best_reward:
                best_reward = total_reward
                self.save_models('best_sac_vpp_model.pth')
            
            # # Periodic saves
            # if (episode + 1) % save_interval == 0:
            #     self.save_models(f'sac_vpp_checkpoint_{episode+1}.pth')
            
            # Logging
            if episode % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
                print(f"Episode {episode}/{num_episodes}, Agent {agent_idx}, "
                      f"Avg Reward: {avg_reward:.2f}, Best: {best_reward:.2f}, "
                      f"Memory Size: {len(self.memory)}")
        
        print("Training complete!")
        return episode_rewards
    
    def save_models(self, filename):
        """Save all agent models"""
        checkpoint = {
            'agents': []
        }
        
        for agent in self.sac.agents:
            agent_state = {
                'policy': agent['policy'].state_dict(),
                'critic': agent['critic'].state_dict(),
                'critic_target': agent['critic_target'].state_dict(),
                'policy_optimizer': agent['policy_optimizer'].state_dict(),
                'critic_optimizer': agent['critic_optimizer'].state_dict(),
            }
            if self.sac.automatic_entropy_tuning:
                agent_state['log_alpha'] = agent['log_alpha']
                agent_state['alpha_optimizer'] = agent['alpha_optimizer'].state_dict()
            
            checkpoint['agents'].append(agent_state)
        
        torch.save(checkpoint, filename)
        print(f"Models saved to {filename}")
    
    def load_models(self, filename):
        """Load all agent models"""
        checkpoint = torch.load(filename, map_location=self.device)
        
        for i, agent_state in enumerate(checkpoint['agents']):
            self.sac.agents[i]['policy'].load_state_dict(agent_state['policy'])
            self.sac.agents[i]['critic'].load_state_dict(agent_state['critic'])
            self.sac.agents[i]['critic_target'].load_state_dict(agent_state['critic_target'])
            self.sac.agents[i]['policy_optimizer'].load_state_dict(agent_state['policy_optimizer'])
            self.sac.agents[i]['critic_optimizer'].load_state_dict(agent_state['critic_optimizer'])
            
            if self.sac.automatic_entropy_tuning and 'log_alpha' in agent_state:
                self.sac.agents[i]['log_alpha'] = agent_state['log_alpha']
                self.sac.agents[i]['alpha_optimizer'].load_state_dict(agent_state['alpha_optimizer'])
        
        print(f"Models loaded from {filename}")
    
    def optimize_grid_dispatch(self, model_path=None, num_runs=5):
        """Run optimization with uncertainty quantification using ensemble"""
        if model_path:
            self.load_models(model_path)
        
        # Set all agents to evaluation mode
        for agent in self.sac.agents:
            agent['policy'].eval()
            agent['critic'].eval()
        
        # Run multiple times to assess robustness
        all_results = []
        
        for run in range(num_runs):
            print(f"\nOptimization Run {run + 1}/{num_runs}")
            self._reset_environment()
            #self.test_data(data_path='')
            actions_battery = []
            actions_ev = []
            uncertainties = []
            total_cost = 0
            total_reward = 0
            
            for t in range(self.time_steps):
                state = self.get_state(t, 0)
                
                # Get action from ensemble (deterministic)
                action = self.sac.select_action(state, deterministic=True)
                uncertainty = self.sac.get_uncertainty(state)
                
                action = np.clip(action, -1, 1)
                
                battery_dispatch = np.ones((self.num_buses, self.num_evs_bus)) * action[0]
                ev_dispatch = self.priority(action[1], t) 
                #ev_dispatch =np.ones((self.num_buses, self.num_evs_bus)) * action[1] # without priority
                
                if t == 22:
                    self.E_ev -= self.EV_drive*self.dist*(1/0.8)
                if t == 30:
                    self.E_ev -= self.EV_drive*self.dist*(1/0.8)
                
                grid_power, min_voltage = self.power_flow(t, ev_dispatch, battery_dispatch)
                
                if grid_power >= 0:
                    cost = grid_power * 1000 * (self.grid_prices[t,0]/100) * 0.5
                else:
                    cost = grid_power * 1000 * (self.grid_prices[t,1]/100) * 0.5
                
                reward = self.calculate_reward(t, grid_power, min_voltage)
                
                total_cost += cost
                total_reward += reward
                
                actions_battery.append(battery_dispatch)
                actions_ev.append(ev_dispatch)
                uncertainties.append(uncertainty)
            
            all_results.append({
                'cost': total_cost,
                'reward': total_reward,
                'actions_battery': actions_battery,
                'actions_ev': actions_ev,
                'uncertainties': uncertainties
            })
            
            print(f"Run {run + 1} - Cost: £{total_cost:.2f}, Reward: {total_reward:.2f}")
        
        # Select best run
        best_run = min(all_results, key=lambda x: x['cost'])
        print(f"\nBest run - Cost: £{best_run['cost']:.2f}, Reward: {best_run['reward']:.2f}")
        
        # Format for visualization
        opt_X = np.concatenate([
            np.array([ev.flatten() for ev in best_run['actions_ev']]).flatten(),
            np.array([bat.flatten() for bat in best_run['actions_battery']]).flatten()
        ])
        
        return opt_X, best_run['cost'], 'optimal', all_results
    
    def visualize_result(self, opt_res, all_results=None):
        """Enhanced visualization with uncertainty bands"""
        EV_state = opt_res[:self.num_buses*self.num_evs_bus * self.time_steps].reshape(
            (self.time_steps, self.num_buses*self.num_evs_bus))
        battery_state = opt_res[self.num_buses*self.num_evs_bus * self.time_steps:].reshape(
            (self.time_steps, self.num_buses*self.num_evs_bus))
        
        self._reset_environment()
        #self.test_data(data_path='')
        self.soc_day_Bat={0:(self.E_B/self.capacity_Bat)}
        self.soc_day_ev={0:(self.E_ev/self.capacity_EV)}
        self.Energy_day_Bat={0:np.mean(self.E_B/self.capacity_Bat)}
        self.Energy_day_ev={0:np.mean(self.E_ev/self.capacity_EV)}
        self.Energy_Bat_std={0:np.std(self.E_B.copy()/self.capacity_Bat)}
        self.Energy_ev_std={0:np.std(self.E_ev.copy()/self.capacity_EV)}
        
        self.P_Bat_day = {}
        self.P_day_ev = {}
        self.voltages = {}
        self.cost = {}
        self.grid_powers = {}
        
        total_cost = 0
        
        for t in range(self.time_steps):
            EV_dispatch = EV_state[t,:].reshape((self.num_buses, self.num_evs_bus))
            battery_dispatch = battery_state[t,:].reshape((self.num_buses, self.num_evs_bus))
            
            if t == 22:
                self.E_ev -= self.EV_drive*self.dist*(1/0.8)
            if t == 30:
                self.E_ev -= self.EV_drive*self.dist*(1/0.8)
            
            net_updated = self.power_flow(t, EV_dispatch, battery_dispatch, process='validation')
            self.grid_powers[t] = net_updated.res_ext_grid.p_mw.values
            
            if self.grid_powers[t] >= 0:
                self.cost[t] = self.grid_powers[t]*1000 * (self.grid_prices[t,0]/100) * (30/60)
            else:
                self.cost[t] = self.grid_powers[t]*1000 * (self.grid_prices[t,1]/100) * (30/60)
            
            self.voltages[t] = net_updated.res_bus.vm_pu.values
            total_cost += self.cost[t][0]
        
        voltages = np.array([self.voltages[t] for t in range(self.time_steps)])
        bat_power = [sum(self.P_Bat_day[t])/1000 for t in range(self.time_steps)]
        EV_power = [sum(self.P_day_ev[t])/1000 for t in range(self.time_steps)]
        grid_power = [self.grid_powers[t][0] for t in range(self.time_steps)]
        costs = [self.cost[t][0]/1000 for t in range(self.time_steps)]
        plt.style.use('seaborn-v0_8-darkgrid')  # Modern style
        plt.figure(figsize=(6,3))
        plt.imshow(voltages.T, aspect='auto', cmap='RdYlGn_r')
        #plt.title('Bus Voltages')
        plt.xlabel('Time Period (30-min step)')
        plt.ylabel('Bus index')
        plt.colorbar(label='Voltage (pu)')
        
        #======================
        plt.figure(figsize=(6,3))
        

        # Find the minimum length to ensure all arrays are the same size
        min_len = min(len(grid_power), len(bat_power), len(EV_power))

        # Truncate all arrays to the same length
        grid_power_aligned = np.array(grid_power[:min_len])
        bat_power_aligned = np.array(bat_power[:min_len])
        EV_power_aligned = np.array(EV_power[:min_len])

        # Create time periods for x-axis
        time_periods = range(min_len)

        # Define attractive color palette
        colors = ['#2E86AB', '#15B01A','#A23B72', '#F18F01']  # Professional blue, magenta, orange

        # Create stacked bar chart with proper handling of positive/negative values
        # First, separate positive and negative components
        grid_pos = np.maximum(grid_power_aligned, 0)
        grid_neg = np.minimum(grid_power_aligned, 0)
        bat_pos = np.maximum(bat_power_aligned, 0)
        bat_neg = np.minimum(bat_power_aligned, 0)
        EV_pos = np.maximum(EV_power_aligned, 0)
        EV_neg = np.minimum(EV_power_aligned, 0)
        
        # Plot positive bars (stacked upward)
        bars1_pos = plt.bar(time_periods, grid_pos, label='Grid Power', 
                            color=colors[0], alpha=0.8, edgecolor='white', linewidth=0.5)
        wind_bottom_pos = np.where(grid_power_aligned >= 0, grid_pos, 0)
        # bars_wind = plt.bar(time_periods, self.wind[:,1], label='Wind Power', bottom=wind_bottom_pos,
        #                     color=colors[1], alpha=0.8, edgecolor='white', linewidth=0.5)
        # For battery: stack on top of positive grid, or start from 0 if grid is negative
        bat_bottom_pos=wind_bottom_pos #+self.wind[:,1]
        bars2_pos = plt.bar(time_periods, bat_pos, bottom=bat_bottom_pos, 
                            color=colors[2], alpha=0.8, edgecolor='white', linewidth=0.5)

        # For EV: stack on top of previous positive values
        EV_bottom_pos = bat_bottom_pos + bat_pos
        bars3_pos = plt.bar(time_periods, EV_pos, bottom=EV_bottom_pos, 
                            color=colors[3], alpha=0.8, edgecolor='white', linewidth=0.5)

        # Plot negative bars (stacked downward)
        bars1_neg = plt.bar(time_periods, grid_neg, 
                            color=colors[0], alpha=0.8, edgecolor='white', linewidth=0.5)

        # For battery: stack below negative grid, or start from 0 if grid is positive
        bat_bottom_neg = np.where(grid_power_aligned < 0, grid_neg, 0)
        bars2_neg = plt.bar(time_periods, bat_neg, bottom=bat_bottom_neg, 
                            color=colors[2], alpha=0.8, edgecolor='white', linewidth=0.5)

        # For EV: stack below previous negative values
        EV_bottom_neg = bat_bottom_neg + bat_neg
        bars3_neg = plt.bar(time_periods, EV_neg, bottom=EV_bottom_neg, 
                            color=colors[3], alpha=0.8, edgecolor='white', linewidth=0.5)

        # Add labels for legend (only for positive bars to avoid duplicates)
        bars2_pos.set_label('Aggreagted Battery Power')
        bars3_pos.set_label('Aggregated EV Power')

        # Add the base net load as a line overlay with better styling
        base_net_load = np.sum(self.P_load, axis=1) - np.sum(self.PV, axis=1)
        base_net_load_aligned = base_net_load[:min_len]
        plt.plot(time_periods, base_net_load_aligned, 
                 label='Base Net Load', linewidth=3, linestyle='--', 
                 color='#E63946', alpha=0.9, marker='o', markersize=4, markevery=5)

        # Highlight the period between 16 and 34 with gradient-like effect
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0)

        # Enhanced styling
        plt.xlabel('Time Period (30-min step)', fontsize=10)
        plt.ylabel('Power (MW)', fontsize=10)
        #plt.title('VPP Optimization Results - Power Distribution', fontsize=12, fontweight='bold', pad=20)

        # Better legend
        plt.legend(loc='lower left', fontsize=10, ncols=2)

        # Enhanced grid
        plt.grid(True)

        # Set background color and remove top/right spines
        ax = plt.gca()
        ax.set_facecolor('#FAFAFA')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#333333')
        ax.spines['bottom'].set_color('#333333')

        # Improve tick formatting
        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11)
        plt.tight_layout()
        plt.show()
        
        plt.figure(figsize=(6,3))
        plt.plot([self.Energy_day_Bat[t] for t in range(48)], label='Aggregated Batteris', linewidth=2,color='orange')
        plt.plot([self.Energy_day_ev[t] for t in range(48)], label='Aggregated EVs', linewidth=2,color='green')
        # Highlight the period between 16 and 34 with gradient-like effect
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0)
        plt.xlabel('Time Period (30-min step)')
        plt.ylabel('Average of All SOCs')
        #plt.title('SOCs of aggregated batteries and EVs')
        ax = plt.gca()
        ax.set_facecolor('#FAFAFA')
        plt.legend()
        plt.grid(True)
        
        plt.figure(figsize=(6,3))
        plt.plot([self.Energy_Bat_std[t] for t in range(48)], label='Aggregated Batteris', linewidth=2,color='orange')
        plt.plot([self.Energy_ev_std[t] for t in range(48)], label='Aggregated EVs', linewidth=2,color='green')
        # Highlight the period between 16 and 34 with gradient-like effect
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0)
        plt.xlabel('Time Period (30-min step)')
        plt.ylabel('Standard deviation of all SOCs')
        #plt.title('SOCs of aggregated batteries and EVs')
        ax = plt.gca()
        ax.set_facecolor('#FAFAFA')
        plt.legend()
        plt.grid(True)
        plt.savefig('Standard_dev.pdf')
        
        fig, ax1=plt.subplots(figsize=(6,3),sharex=True)
        ax = plt.gca()
        ax.set_facecolor('#FAFAFA')
        ax1.bar(range(self.time_steps), costs, alpha=0.7, label='Cost per period (K£)')
        ax1.set_xlabel('Time Period (30-min step)')
        ax1.set_ylabel('Cost (£)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax2 = ax1.twinx()
        ax2.plot(self.grid_prices[:,0]/100, color='gold', linewidth=2, label='Import Price (£/kWh)', linestyle='--')
        ax2.plot(self.grid_prices[:,1]/100, color='orange', linewidth=2, label='Export Price (£/kWh)', linestyle='--')
        ax2.set_ylabel('Price (£/kWh)', color='orange')
        ax2.tick_params(axis='y', labelcolor='orange')
        # ax2.set_ylim(bottom=min(costs))
        mpl_axes_aligner.align.yaxes(ax1, 0, ax2, 0, 0.5)
        #plt.title('Electricity Costs and Prices')
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2,loc=3)
        plt.text(0,0.75, f'Total cost: £{total_cost:.2f}', fontsize=10)
        plt.grid(False)
        plt.tight_layout()
        plt.show()
        
        #plot all SOCs of EVs
        soc_matrix = np.array([self.soc_day_ev[t].flatten() for t in range(48)])
        plt.figure(figsize=(6, 3))
        plt.plot(soc_matrix[:,0], color="lightgray", alpha=0.08, linewidth=0.8,label=f'Individual SOCs of {self.num_buses*self.num_evs_bus} EVs')
        plt.plot(soc_matrix[:,1:], color="lightgray", alpha=0.08, linewidth=0.8)
        plt.plot(soc_matrix.mean(axis=1), color="green", linewidth=2, label="Average SOC of EVs")
        ax = plt.gca()
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0) 
        ax.set_facecolor('#FAFAFA')
        plt.xlabel('Time Period (30-min step)')
        plt.ylabel("State of Charge (SoC)")
        plt.legend()
        plt.grid(False, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        #plot all SOCs of batteries
        soc_matrix = np.array([self.soc_day_Bat[t].flatten() for t in range(48)])
        plt.figure(figsize=(6, 3))
        plt.plot(soc_matrix[:,0], color="lightgray", alpha=0.08, linewidth=0.8,label="Individual SOCs of 992 Batteries")
        plt.plot(soc_matrix[:,1:], color="lightgray", alpha=0.08, linewidth=0.8)
        plt.plot(soc_matrix.mean(axis=1), color="orange", linewidth=2, label="Average SOC of Batteries")
        ax = plt.gca()
        plt.axvspan(16, 34, alpha=0.15, color='gold', label='Driving Period', zorder=0)
        ax.set_facecolor('#FAFAFA')
        plt.xlabel('Time Period (30-min step)')
        plt.ylabel("State of Charge (SoC)")
        plt.legend()
        plt.grid(False, alpha=0.3)
        plt.tight_layout()
        plt.show()
        return total_cost


if __name__ == "__main__":
    try:
        print("="*60)
        print("Robust Multi-Agent VPP Optimization with SAC")
        print("="*60)
        
        # Create VPP optimization instance
        grid_opt = RobustVPPOptimRL()
        
        # Check for existing model
        model_path = 'best_sac_vpp_model.pth'
        
        if os.path.exists(model_path):
            print(f"\nFound existing model: {model_path}")
            response = input("Load existing model? (y/n): ").lower()
            
            if response == 'y':
                opt_X, opt_cost, status, all_results = grid_opt.optimize_grid_dispatch(
                    model_path, num_runs=5)
                print(f"\nOptimization Status: {status}")
                print(f"Cost Range: £{min(r['cost'] for r in all_results):.2f} - "
                      f"£{max(r['cost'] for r in all_results):.2f}")
            else:
                
                print("1. Continue training from best model")
                print("2. Train new model from scratch")
                response = input("\nSelect option (1-2): ").strip()
                if response=='1':
                    grid_opt.load_models(model_path)
                    num_episodes = int(input("Number of additional episodes to train: "))
                else:
                    print("\nTraining new model...")
                    num_episodes=10000
                rewards = grid_opt.train(num_episodes=num_episodes, save_interval=50)
                
                # Plot training progress
                plt.figure(figsize=(6, 3))
                plt.plot(rewards, linewidth=2, alpha=0.8)
                window = 10
                moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
                plt.plot(range(window-1, len(rewards)), moving_avg, 
                        linewidth=3, color='red', label=f'{window}-episode moving average')
                # plt.title('SAC Training Progress', fontsize=14, fontweight='bold')
                plt.xlabel('Episode', fontsize=12)
                plt.ylabel('Total Reward', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                #plt.savefig('sac_training_progress.png', dpi=300)
                ax = plt.gca()
                ax.set_facecolor('#FAFAFA')
                plt.legend()
                plt.grid(True)
                plt.show()
                
                opt_X, opt_cost, status, all_results = grid_opt.optimize_grid_dispatch(
                    model_path, num_runs=5)
        else:
            print("\nNo existing model found. Training new model...")
            rewards = grid_opt.train(num_episodes=10000, save_interval=50)
            
            # Plot training progress
            plt.figure(figsize=(6, 3))
            plt.plot(rewards[11:], linewidth=2, alpha=0.8)
            window = 10
            moving_avg = np.convolve(rewards[11:], np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards[11:])), moving_avg, 
                    linewidth=3, color='red', label=f'{window}-episode moving average')
            # plt.title('SAC Training Progress', fontsize=14, fontweight='bold')
            plt.xlabel('Episode', fontsize=12)
            plt.ylabel('Total Reward', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            #plt.savefig('sac_training_progress.png', dpi=300)
            ax = plt.gca()
            ax.set_facecolor('#FAFAFA')
            plt.legend()
            plt.grid(True)
            plt.show() 

            
            opt_X, opt_cost, status, all_results = grid_opt.optimize_grid_dispatch(
                model_path, num_runs=5)
        
        # Visualize results
        final_cost = grid_opt.visualize_result(opt_X, all_results)
        
        print("\n" + "="*60)
        print("EXECUTION COMPLETED SUCCESSFULLY")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nError in main execution: {e}")
        import traceback
        traceback.print_exc()