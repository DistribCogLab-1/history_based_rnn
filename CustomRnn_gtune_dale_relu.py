
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)

import sys
import os
import re
import warnings
import gc
import random
import string
import sqlite3
import math

import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.std import tqdm
import pandas as pd
import seaborn as sns

from scipy.stats import truncnorm

from collections import Counter, namedtuple
from itertools import combinations, product, accumulate

from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import locale
import datetime

import torch.nn.functional as F  # Import the functional API

# Set the locale to Japanese
locale.setlocale(locale.LC_TIME, 'ja_JP')

# Define the namedtuple only once, outside Class
ReinitData = namedtuple('ReinitData', ['Tepoch', 'Replace_Idx'])

class CustomDataset(Dataset):
    def __init__(self, u, z):
        self.u = u
        self.z = z
        

    def __len__(self):
        return len(self.u)

    def __getitem__(self, idx):

        try:
            return self.u[idx], self.z[idx]
        except Exception as e:
            print(f"Error loading data at index {idx}: {e}")
            raise

class SettingsDict(dict):
    def __setitem__(self, key, value):
        if key not in self:
            raise KeyError(f"Cannot add new key: '{key}' is not allowed.")
        super().__setitem__(key, value)

class CustomRnnStruct(nn.Module):
    def __init__(self, N, Prop_PUL,Prop_TRN,apply_dale, prop_inh, prop_som,prob_rec,gain, input_size, output_size, tausRange, ppc_rate_String, pul_rate_String, trn_rate_String, device=None, NewModel=None, SubModelName = None, db_path = None):
        super(CustomRnnStruct, self).__init__()

        if NewModel is None:
            raise ValueError("Specify if Model is New")
        assert NewModel is True or NewModel is False, "The value must be True or False"

        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||
        #||||||||| INITILIASE VALUES BASED ON SETTINGS |||||||||
        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||

        # All Neurons
        
        Neuron_idx = np.arange(N, dtype=np.uint16)
        

        N_TRN = int(np.round(Prop_TRN*N))
        N_PUL = int(np.round(Prop_PUL*N))



        #==============================
        #======== PPC Index============
        #==============================

        N_PPC = int(N - N_TRN - N_PUL)
        PPC_idx = Neuron_idx[0:N_PPC]
        PPC_N = len(PPC_idx)

        # Assign Inhibitory Neurons
        num_PPCinh = int(np.floor(N_PPC*prop_inh))
        PPCinh_idx = np.random.choice(PPC_idx,size=num_PPCinh,replace=False)
        PPCexh_idx = np.delete(PPC_idx, PPCinh_idx)

        # Calculate Number of Excititory and Inhibitory (PV and SomN) Neurons
        PPCexh_N = len(PPCexh_idx)
        PPCinh_N = len(PPCinh_idx)


        # Assign Som Neurons (Subset of Inhibitory Neurons) 
        num_som = int(np.floor(PPCinh_N *prop_som))
        PPCsomM_idx = np.random.choice(PPCinh_idx,size=num_som,replace=False)
        PPCsomM_N = len(PPCsomM_idx)

        #==============================
        #======== PUL Index============
        #==============================

        PULexh_idx  = Neuron_idx[N_PPC:N_PPC+N_PUL]
        PULexh_N = len(PULexh_idx)

        #==============================
        #======== TRN Index============
        #==============================

        TRNinh_idx = Neuron_idx[N_PPC+N_PUL:N_PPC+N_PUL+N_TRN]
        TRNinh_N = len(TRNinh_idx)

        assert(sum( PPCexh_idx >= 0)+  sum( PPCinh_idx >= 0 )+ sum( PULexh_idx >= 0 )+ sum( TRNinh_idx >= 0 ) == N )


        StructureMask = np.zeros((N,N))

        #---------------------------------
        #------PPC To PPC Connections-----
        # --------------------------------

        # PPC -> PPC
        for To in PPC_idx:
            for From in PPC_idx:
                StructureMask[To,From] = 1

        # PPC_Inh -> PPC_Som
        for To in PPCsomM_idx:
            for From in PPCinh_idx:
                StructureMask[To,From] = 0


        #---------------------------------
        #--PPC Connections To Other Areas-
        # --------------------------------

        #PPC_Exh - > PUL_Exh
        for To in PULexh_idx:
            for From in PPCexh_idx:
                StructureMask[To,From] = 1


        #PPC_Exh to Trn_Inh
        for To in TRNinh_idx:
            for From in PPCexh_idx:
                StructureMask[To,From] = 1

        #---------------------------------
        #------Thalmas Connections--------
        # --------------------------------


        #PUL_Exh - > PPC (ALL)
        for To in PPC_idx:
            for From in PULexh_idx:
                StructureMask[To,From] = 1

        #PUL_Exh - > TRN Inh
        for To in TRNinh_idx:
            for From in PULexh_idx:
                StructureMask[To,From] = 1



        # TRN_Inh -> PUL_Exh
        for To in PULexh_idx:
            for From in TRNinh_idx:
                StructureMask[To,From] = 1

        #*********************************
        # ****** Synaptic Type Mask ******
        #*********************************
        SynapticTypeMask = np.ones((N,N)) # Initialize every Neuron to Excitatory

        #---------------------------------
        #------PPC To PPC Connections-----
        # --------------------------------

        # PPC Inh -> All Neurons
        for To in Neuron_idx:
            for From in PPCinh_idx:
                SynapticTypeMask[To,From] = -1


        #---------------------------------
        #------Thalmas Connections--------
        # --------------------------------

        #----------- PUL -----------------

        # Only Pul Exh

        #------------TRN------------------

        # TRN_Inh -> All Neurons
        for To in Neuron_idx:
            for From in TRNinh_idx:
                SynapticTypeMask[To,From] = -1

        SynapseMask= np.multiply(SynapticTypeMask,StructureMask)
        
        #--------------------------------------------------------

        # Input Weights (Not Trained)
        Win_init = np.random.normal(loc=0.0, scale=1.0, size=(N, input_size))
        
        # Recurrent Matrix (Trained)
        Wr_init = np.zeros((N, N), dtype = np.float16)
        idx = np.where(np.random.rand(N, N) < prob_rec)
        Wr_init[idx[0], idx[1]] = np.random.normal(loc=0, scale=1.0, size=len(idx[0]))
        Wr_init = Wr_init/np.sqrt(N*prob_rec)*gain # scale by a gain to make it chaotic
        if apply_dale == True:
            Wr_init = np.abs(Wr_init)
        
        # Synaptic Time Constant (Trained)
        a = 0.75        # bound
        mu = 0.0        # mean
        sigma = 0.25    # standard deviation

        lower = (-a - mu) / sigma
        upper = ( a - mu) / sigma
        tauS_init = truncnorm.rvs(lower, upper, loc=mu, scale=sigma, size=(N,1))

        # Readout Weights (Trained)
        Wout_init = np.random.normal(loc=0.0, scale=1.0, size=(output_size, N))/100
        
        #---------------------------------------------------------

        # Optogenetic Mask 
        WrSize = Wr_init.shape
        OptoMask = torch.ones(WrSize,device=device)
        WinSize = Win_init.shape
        OptoMaskIn = torch.ones(WinSize,device=device)


        PPC_Params_Dict = {"negative_slope":0.01,"max":20,"alpha":1, "centre":0,"fmax":20,"beta":1,"c":9}
        PUL_Params_Dict = {"negative_slope":0.01,"max":20,"alpha":1, "centre":0,"fmax":20,"beta":1,"c":9}
        TRN_Params_Dict = {"negative_slope":0.01,"max":20,"alpha":10,"centre":9,"fmax":20,"beta":1,"c":9}

        
        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||
        #||||||||| CREATE CLASS DATA MEMBERS |||||||||||||||||||
        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||

        self.NumberOfFits = 0
        self.Tepoch = 0
        self.Session = 0



        if db_path == None:
            # Define the characters you want to include (letters and digits)
            characters = string.ascii_letters + string.digits
            if SubModelName == None:
                self.dataBasePath = os.path.join(os.getcwd(), "RNNmodelDB")
            else:
                self.dataBasePath = os.path.join(os.getcwd(), "RNNmodelDB",SubModelName)
            if not os.path.exists(self.dataBasePath):
                os.makedirs(self.dataBasePath)
            NumDB = str(len([name for name in os.listdir(self.dataBasePath) if name.endswith('.db') and os.path.isfile(os.path.join(self.dataBasePath, name))]))
            self.modelSigniture ='RateRNNstruct'+'NUM'+ NumDB 
            # Create a new SQLite database with the same name as the folder inside the new folder
            self.db_path = os.path.join(self.dataBasePath, f"{self.modelSigniture}.db")
        
        self.dType = torch.float32

        # Initialize device as None
        self.device = device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu'
        print("Device Selected: ", self.device)


        self.N = N
        self.apply_dale = apply_dale
        self.prop_inh = prop_inh
        self.prop_som = prop_som
        self.prob_rec = prob_rec
        self.Prop_PUL = Prop_PUL
        self.Prop_TRN = Prop_TRN
        self.gain = gain
        self.tausRange = tausRange

        self.ppc_rate_String = ppc_rate_String
        self.pul_rate_String = pul_rate_String
        self.trn_rate_String = trn_rate_String

        self.rate_PPC_Params = PPC_Params_Dict
        self.rate_PUL_Params = PUL_Params_Dict
        self.rate_TRN_Params = TRN_Params_Dict

   
        assert(self.prop_inh >= 0 and self.prop_inh <= 1)
        assert(self.prop_som >= 0 and self.prop_som <= 1)

                
        # ------Number-------
        # PPC
        self.PPC_N = PPC_N 
        self.PPCexh_N = PPCexh_N
        self.PPCinh_N = PPCinh_N
        self.PPCsomM_N = PPCsomM_N
        # Thalamus
        self.PULexh_N = PULexh_N
        self.TRNinh_N = TRNinh_N
        

        # ---- Structure Details ----
        # PPC
        self.PPC_idx = PPC_idx
        self.PPCexh_idx = PPCexh_idx
        self.PPCinh_idx = PPCinh_idx
        self.PPCsomM_idx = PPCsomM_idx
        # Thalamus
        self.PULexh_idx = PULexh_idx 
        self.TRNinh_idx = TRNinh_idx

        # Create Synaptic Mask which convert columns 
        
        
        self.StructureMask = torch.tensor(StructureMask, dtype=self.dType, device=self.device, requires_grad=False)
        self.SynapticTypeMask = torch.tensor(SynapticTypeMask, dtype=self.dType, device=self.device, requires_grad=False)
        self.SynapseMask = torch.tensor(SynapseMask, dtype=self.dType, device=self.device, requires_grad=False)
  
        self.Win = torch.tensor(Win_init, dtype=self.dType, device=self.device, requires_grad=False)
        self.Wr_init = torch.tensor(Wr_init, dtype=self.dType, device=self.device, requires_grad=False)
        self.tauS_init = torch.tensor(tauS_init, dtype=self.dType, device=self.device, requires_grad=False)
        self.Wout_init = torch.tensor(Wout_init, dtype=self.dType, device=self.device, requires_grad=False)

    
        # Parameters that are learned 
        self.raw_Wr = nn.Parameter(torch.tensor(Wr_init, dtype=self.dType, device=self.device), requires_grad=True)
        self.Wout = nn.Parameter(torch.tensor(Wout_init, dtype=self.dType, device=self.device), requires_grad=True)
        self.raw_tauS = nn.Parameter(torch.tensor(tauS_init, dtype=self.dType, device=self.device), requires_grad=True)
        self.b_out = nn.Parameter(torch.tensor(np.random.rand(1)[0], dtype=self.dType, device=self.device), requires_grad=True)

        self.Wr = torch.relu(self.raw_Wr) 
        self.tauS = self.tausRange[0] + (self.tausRange[1] - self.tausRange[0]) * torch.sigmoid(self.raw_tauS)

        # Optogentic Mask to Suppress Neurons
        self.OptoMask = OptoMask
        self.OptoMaskIn = OptoMaskIn

        # Performance on Evaluation
        self.EvalTrainTotalPerform = None

        self.EvalTrainDiscrimPerform = None     
        self.EvalTrainDiscrimPerformRight = None
        self.EvalTrainDiscrimPerformLeft = None

        self.EvalTrainCatchPerform =  None
        self.EvalTrainCatchPerformRight = None
        self.EvalTrainCatchPerformLeft = None

        


        
        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||
        #||||||||| CREATE MODEL SIGNITURE AND DATABASE |||||||||
        #|||||||||||||||||||||||||||||||||||||||||||||||||||||||

        if db_path == None:

            # Create the new folder if it doesn't already exist
            if not os.path.exists(self.dataBasePath):
                os.makedirs(self.dataBasePath)
                print(f"Directory '{self.modelSigniture}' created.")

            #Create DB for Storage
            self.create_database()
            Validation = {"TotalPerform_mean":0,
            "Discrim_mean":0,                   
            "DiscrimRight_mean":0,
            "DiscrimLeft_mean":0,
            "Catch_mean":0,
            "CatchRight_mean":0,
            "CatchLeft_mean":0,
            "CatchAmbig_mean":0
            }


            initSettings ={"sequence_length":0,
                           "delay_length":0,
                           "Delays":[0,200,400,600],
                           "DelayProbs":[0.25, 0.25, 0.25, 0.25],
                           "T":200,
                           "number_of_trials":6,
                           "delay_target":0

            }

            self.save_rnn_to_db(Validation,initSettings)

        else:
            self.db_path = db_path
            self.load_rnn_from_db(db_path)


    def forwardTrain(self, settings, u, x0=None, step=None):

        batch_size = u.shape[0] 
        blockSteps = u.shape[1]
        input_size = self.Win.shape[1]
        output_size = self.Wout.shape[0]

        N = self.N
        Device = self.device

        PPCn = self.PPC_N
        PULn = self.PPC_N + self.PULexh_N
        TRNn = self.PPC_N + self.PULexh_N + self.TRNinh_N

        # Set Up State Vectors and Output for analysis after Compuatation
        #x = torch.zeros(batch_size, N, blockSteps, device="cpu", requires_grad=False)
        #r = torch.zeros(batch_size, N, blockSteps, device="cpu", requires_grad=False)

        # ---- initial state ----
        xu = x0.to(Device)

        
        # compute rates from xu
        ru = torch.zeros((batch_size, N), dtype=self.dType, requires_grad=False, device=Device)
        ru_new = torch.zeros_like(ru)
        ru_new[:, 0:PPCn]    = self.rateFunction(xu[:, 0:PPCn],     BrainArea="PPC", RateParams=self.rate_PPC_Params)
        ru_new[:, PPCn:PULn] = self.rateFunction(xu[:, PPCn:PULn],  BrainArea="PUL", RateParams=self.rate_PUL_Params)
        ru_new[:, PULn:TRNn] = self.rateFunction(xu[:, PULn:TRNn],  BrainArea="TRN", RateParams=self.rate_TRN_Params)
        ru = ru_new


        ou = ru @ self.Wout.T + self.b_out  # (batch_size, output_size)
        o_list = [ou]  # (B, out) per time

        #x[:, :, 0] = xu.detach().cpu()
        #r[:, :, 0] = ru.detach().cpu()

        # /////////////////////////
        # /// Precomputed Values///
        # /////////////////////////

        self.Wr = torch.relu(self.raw_Wr) # "Dales law" and and getting the absolute of the matrix
        self.tauS = self.tausRange[0] + (self.tausRange[1] - self.tausRange[0]) * torch.sigmoid(self.raw_tauS) 
  
        dt = 1
        WrReal = torch.mul(self.Wr, self.SynapseMask)
        alpha = (dt / self.tauS).view(1, -1)  # (1, N)
        Win_T = self.Win.T

        assert Win_T.shape[0] == 1, "Only One Input Dimension is Possible"
        uTensor = u.view(batch_size, blockSteps, 1)

        for t in range(1, blockSteps):

            uStep = uTensor[:, t - 1, :]          # (batch_size, 1)
            inputStep = torch.mul(torch.matmul(uStep, Win_T), alpha)  # (batch_size, N)

            recurrentStep = torch.mul((WrReal @ ru.T).T, alpha)       # (batch_size, N)
            previousStep = torch.mul(1 - alpha, xu)                   # (batch_size, N)

            xu = previousStep + recurrentStep + inputStep             # (batch_size, N)

            if t == step-1:
                xuStep = xu.detach()

            ru_new = torch.zeros_like(ru)
            ru_new[:, 0:PPCn]    = self.rateFunction(xu[:, 0:PPCn],     BrainArea="PPC", RateParams=self.rate_PPC_Params)
            ru_new[:, PPCn:PULn] = self.rateFunction(xu[:, PPCn:PULn],  BrainArea="PUL", RateParams=self.rate_PUL_Params)
            ru_new[:, PULn:TRNn] = self.rateFunction(xu[:, PULn:TRNn],  BrainArea="TRN", RateParams=self.rate_TRN_Params)
            ru = ru_new

            ou = ru @ self.Wout.T + self.b_out  # (batch_size, output_size)
            o_list.append(ou)

            #x[:, :, t] = xu.detach().cpu()
            #r[:, :, t] = ru.detach().cpu()

        o_pred = torch.stack(o_list, dim=2)  # (B, out, T)

        return o_pred.squeeze(), xuStep

    

    def train_block(self, train_data, settings,nB):

        u = train_data["u"]
        z = train_data["z"]

        num_epochs = settings["num_epochs"]
        lr = settings["lr"]
        betas = settings["betas"]
        weight_decay = settings["weight_decay"]



        if settings["optimizer"] == "AdamW":
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, betas=betas, weight_decay=weight_decay,fused=True)
        elif settings["optimizer"] == "Muon":
            optimizer = torch.optim.Muon(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError("No Optimizer Selected")

        if settings["LR_Scheduler"] == "CosineAnnealingLR":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_epochs//settings["LrDips"],eta_min=lr*settings["eta_min"])
        elif settings["LR_Scheduler"] == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=settings["factor"], patience=settings["patience"], verbose=False,threshold=0.0001,min_lr=lr*settings["eta_min"])
        

        dataset = CustomDataset(u,z)
        batch_size = settings["batch_size"]  # Choose an appropriate batch size

        # Create a DataLoader
        
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=settings["shuffle_data"], num_workers=0)
        
        optimizer.zero_grad()


        # Initialize TensorBoard writer
        writer = SummaryWriter()    

        BreakFlag = 0
        CatchPerformHistory = list()

        loss_func = nn.MSELoss()

        for epoch in tqdm(range(num_epochs),desc="Epoch",leave=True,disable=True):
            print_loading_bar(epoch, num_epochs)
            if settings["LR_Scheduler"] == "CosineAnnealingLR":
                current_lr = scheduler.get_last_lr()[0]
            elif settings["LR_Scheduler"] == "ReduceLROnPlateau":
                current_lr = optimizer.param_groups[0]['lr']
            else:
                current_lr = optimizer.param_groups[0]['lr']


            lossEpoch = []

            for batch_idx, sample in enumerate(data_loader):

                us, zs = sample[0].to(self.device), sample[1].to(self.device)
                # Batch size: use us, not u
                batch_size = us.size(0)
                T = us.size(1)  # timesteps

                # Truncated BPTT hyperparameters
                window = settings.get("window", T)         # default: full sequence if not set
                step = settings.get("bptt_step", window)   # default: k2 == k1 if not set
                

                lossEpoch_batch = []
                xu = torch.randn((batch_size, self.N), dtype=self.dType, requires_grad=False, device=self.device) / 500


                # Walk through the sequence in truncated windows
                for t0 in range(0, T, step):

                    tend = t0+window
                    if tend > T:
                        break
                    t1 = min(T, tend)     

                    u_window = us[:, t0:t1]  
                    z_window = zs[:, t0:t1]

                    # Forward pass on this chunk, starting from h
                    o_window, xu = self.forwardTrain(settings, u_window, x0=xu, step=step)

                    # Compute loss on this chunk
                    loss_window = loss_func( o_window, z_window)

                    # For logging: keep unnormalized chunk loss
                    lossEpoch_batch.append(loss_window.detach())
                    
                    # Backprop through *this* chunk only
                    loss_window.backward()
                 
                    if settings["GradientClipping"]:
                        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=settings["max_gradient_norm"], norm_type=2)

                    t0+=step

                
                
                
                # After all chunks for this batch:
                batch_loss_avg = torch.stack(lossEpoch_batch).mean().item()
                lossEpoch.append(batch_loss_avg)
                Loss = sum(lossEpoch) / len(lossEpoch)




                if (batch_idx + 1 == len(data_loader)):
                    
                    writer.add_scalar('Loss/train', Loss, epoch)
                    writer.add_scalar('Learning Rate', current_lr, epoch)
                    for name, param in self.named_parameters():
                        if param.requires_grad and param.grad is not None:
                            writer.add_scalar(f'Gradients/{name}_norm', param.grad.norm(), epoch)


                optimizer.step()
                optimizer.zero_grad()

                if settings["Clamping"]:
                    with torch.no_grad():
                        if (self.tauS > self.tausRange[1]).any():
                            self.tauS.clamp_(max=self.tausRange[1])
                        if (self.tauS < self.tausRange[0]).any():
                            self.tauS.clamp_(min=self.tausRange[0])
                        if (self.Wr < 0).any():
                            self.Wr.clamp_(min=0, max=None)

                # --------- End Of Batch ----------------------------



                        
            if settings["num_epochs"] > 3:
                if settings["LR_Scheduler"] == "CosineAnnealingLR":
                    scheduler.step()  
                if settings["LR_Scheduler"] == "ReduceLROnPlateau":
                    scheduler.step(Loss)



            self.Tepoch = self.Tepoch + 1

            # validate

            if (settings["Validate"] == True and epoch % settings["ValFreq"] == 0) and epoch >= settings["begin_eval"]:
                finalEval = True
                with torch.no_grad():
                    EvalOutput = self.EvalModel(settings,finalEval,[],False)

                    writer.add_scalar(f'Validation/Discrim', EvalOutput["eval_perf_discrim_mean"], epoch)
                    writer.add_scalar(f'Validation/Catch', EvalOutput["eval_perf_catch_mean"], epoch)

                    writer.add_scalar(f'Validation/Discrim_Left', EvalOutput["eval_perf_discrim_left_mean"], epoch)
                    writer.add_scalar(f'Validation/Discrim_Right', EvalOutput["eval_perf_discrim_right_mean"], epoch)

                    writer.add_scalar(f'Validation/Catch_Left', EvalOutput["eval_perf_catch_left_mean"], epoch)
                    writer.add_scalar(f'Validation/Catch_Right', EvalOutput["eval_perf_catch_right_mean"], epoch)

                    CatchPerformHistory.append(EvalOutput["eval_perf_catch_mean"])

                    CatchAverage = 1
                    if len(CatchPerformHistory) > settings["StartCatchAverage"]:
                        CatchAverage = sum(CatchPerformHistory)/len(CatchPerformHistory)
                        CatchPerformHistory.pop(0)

                    
                    #print("Catch Average: ", CatchAverage)

                    if  ((CatchAverage < 0.2 and EvalOutput["eval_perf_catch_mean"] < 0.5) ) and ( settings["delay_target"] > 0 ):
                        print("\n")
                        print("Unrecoverable Catch Performance! Break")
                        BreakFlag = 2
                        break
                        
                    if EvalOutput["eval_perf_discrim_mean"] >= settings["perf"] and EvalOutput["eval_perf_catch_mean"] >= settings["catch_perf"]:
                        print("\n")
                        print("Performance Crieteia Reached! Break")
                        BreakFlag = 1
                        break

            #--------------End Of Epoch-----------------------------------
        
        Validation = {"TotalPerform_mean":EvalOutput["eval_perf_mean"],
                      "Discrim_mean":EvalOutput["eval_perf_discrim_mean"],                   
                      "DiscrimRight_mean":EvalOutput["eval_perf_discrim_right_mean"],
                      "DiscrimLeft_mean":EvalOutput["eval_perf_discrim_left_mean"],
                      "Catch_mean":EvalOutput["eval_perf_catch_mean"],
                      "CatchRight_mean":EvalOutput["eval_perf_catch_right_mean"],
                      "CatchLeft_mean":EvalOutput["eval_perf_catch_left_mean"],
                      "CatchAmbig_mean":EvalOutput["eval_perf_catch_ambig_mean"]}  
                
         
        # Extract the state dictionary (parameters)
        self.save_rnn_to_db(Validation,settings)

        #--------------End Of Session-----------------------------------
        # Close the writer when done
        writer.close()
 
        return Loss, BreakFlag
    
    
    def stimInputTrial_Train(self,settings, nB, stimHistCalc,Sample,sample_type):
        # Pips - Total Number of High and Low Pips
        # T - Number of Timesteps per Trial
        # stim_on -  Timestep when stim turns on
        # stim_dur - Timesteps of stim on
        # nB - Block Number
        # histConst - History Constraint
        # stimHist - stimHistory in block
        Pips = settings["Pips"]
        T = settings["T"]
        stim_on = settings["stim_on"]
        stim_dur = settings["stim_dur"]
        hist = settings["number_of_trials"] - 1

        if sample_type == "Train":
            sequences = settings["sequences"] # 2**10
        elif sample_type == "Test":
            sequences = settings["GPU_Eval_Blocks"] * settings["BlockMultiplier"] # 20
        else:
            raise ValueError("sample_type should be Train or Test")


        if Sample == "Uniform":
            ProbArray = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        if Sample == "Pure":
            ProbArray = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00]
        if Sample == "Standard":
            #               [55%, 60%, 65%, 70%, 75%, 80%, 85%, 90%, 95%, 100%]

            #print("Standard ",nB," ",sequences)
            if nB < sequences *0.2:
                ProbArray = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00]
            elif nB < sequences*0.4:
                ProbArray = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.10, 0.80]
            elif nB < sequences*0.6:
                ProbArray = [0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.10, 0.10, 0.10, 0.60]
            elif nB < sequences*0.8:
                ProbArray = [0.0, 0.0, 0.0, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.40]
            else:
                ProbArray = [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]

        #print(ProbArray)
        SideChoice = np.random.rand(); #print("SideChoice: ", SideChoice)
        if SideChoice > 0.5:
            # Right Stim
            n = np.random.choice([11,12,13,14,15,16,17,18,19,20],1,replace=True,p=ProbArray).item()
            label = 1
        else:
            # Left Stim
            n = np.random.choice([9,8,7,6,5,4,3,2,1,0],1,replace=True,p=ProbArray).item()
            label = -1

        if len(stimHistCalc) == hist:
            n = 10
            label = 0

        stimMix = n/Pips;#print(stimMix) 
        if label != 0:
            stimHistCalc.append(stimMix)

        #print("stimHist: ",stimHist)
        RightStim = np.ones((1,n))
        LeftStim  = -1*np.ones((1,Pips-n))

        stim = np.concatenate((RightStim, LeftStim), axis=1)
        shuffled_stimIn = np.random.permutation(stim.flatten())
        Map = stim_dur/Pips
        repeat_stimIn = np.repeat(shuffled_stimIn ,Map)
        stimIn = repeat_stimIn.reshape((1,int(Pips*Map)))

        u = np.zeros((1, T))
        u[0, stim_on:stim_on+stim_dur] = stimIn

        if ( (label != 0)  ) and (settings["EvalCatchTrialOnly"] == True) and sample_type == "Test":
            u = np.zeros((1, T))

        return u, label, stimHistCalc, nB
       
    def targetOutTrial_Train(self,settings,label,stimHistCalc,sample_type):

        T = settings['T']
        stim_on = settings['stim_on']
        stim_dur = settings['stim_dur']
        stim_delay = settings['stim_delay']
        catch_decision_Train_on = settings['catch_decision_Trian_on']
        stim_drift_flag_discrim = False
        stim_drift_flag_infer = False
        stim_resp = stim_on+stim_dur+stim_delay

        z = np.zeros((1, T))
        driftProbVar = np.random.rand()
        if label == 1: # Right Trial
            if settings["StimDrift_Flag"] == True and  np.mean(stimHistCalc) < settings["Ambiguous_Thres_R"] and stimHistCalc[-1] < settings["Ambiguous_Thres_R"] and (driftProbVar < settings["Drift_Prob_Discrim"]):
                z[0, stim_resp:] = -1 # Point Left Direction
                stim_drift_flag_discrim = True
            else:          
                z[0, stim_resp:] =  1 # Point Right Direction
                stim_drift_flag_discrim = False

        elif label == -1: # Left Trial
            if settings["StimDrift_Flag"] == True and np.mean(stimHistCalc) > settings["Ambiguous_Thres_L"] and stimHistCalc[-1] > settings["Ambiguous_Thres_L"] and (driftProbVar < settings["Drift_Prob_Discrim"]):
                z[0, stim_resp:] =  1 # Point Right Direction 
                stim_drift_flag_discrim = True
            else:
                z[0, stim_resp:] = -1 # Point Left Direction
                stim_drift_flag_discrim = False
        else: # Catch Trial

            if catch_decision_Train_on == True:

                stimMean = np.mean(stimHistCalc)
                driftProbVar = np.random.rand()
                if stimMean >= 0.5:
                    #print("Catch Go Right")
                    if settings["StimDrift_Flag"] == True and (driftProbVar < settings["Drift_Prob_Infer"]):
                        z[0, stim_resp:] = -1
                        stim_drift_flag_infer = True
                    else:
                        z[0, stim_resp:] = 1
                        stim_drift_flag_infer = False
                else:
                    #print("Catch Go Left")
                    if settings["StimDrift_Flag"] == True and (driftProbVar < settings["Drift_Prob_Infer"]):
                        z[0, stim_resp:] = 1
                        stim_drift_flag_infer = True
                    else:
                        z[0, stim_resp:] = -1
                        stim_drift_flag_infer = False

        if (settings["TrainCatchTrialOnly"] == True) and label != 0 and sample_type == "Test":
            z = np.zeros((1, T))

        return z, stim_drift_flag_discrim, stim_drift_flag_infer

    def generateData(self,settings,sample_type,NB):

        # ---------------------------------
        # ----------- INPUTS --------------
        # ---------------------------------
        #print("--------------------------------------")
        #print("---------------Generate Data----------")
        #print("--------------------------------------")

        delays = settings["Delays"]


        delay_target = settings["delay_target"] # 0 <-> 3000
        number_of_trials = settings["number_of_trials"] # 6: 5 discrim, 1 infer
        number_of_delays = number_of_trials - 1
        trial_length  = settings["T"] # 200

        if sample_type == "Train":
            sequences = settings["sequences"] # 2**10
        elif sample_type == "Test":
            sequences = settings["GPU_Eval_Blocks"] # 20
        else:
            raise ValueError("sample_type should be Train or Test")

        #print("sequences from settings",sequences)
        accumulated_sequences = NB*sequences
        #print("accumulated Sequences: ", accumulated_sequences)

        # ---------------------------------
        # ---------------------------------
        # ---------------------------------



        # All possible choices
        all_combos = list(product(delays, repeat=number_of_delays))

        # Desired constraints

        all_sums = np.unique(np.sum(all_combos,axis=1))
        delay_target_sum = int(all_sums[np.abs(all_sums - delay_target).argmin()])

        # Filter by sum
        valid = [ list(c) for c in all_combos if sum(c) == delay_target_sum]

        if np.any(np.sum(valid,axis=1) != delay_target): # just send a warning that the above operation adjusted values
            print("np.sum(valid)",np.sum(valid))
            print("delay_target",delay_target)
            warnings.warn("Delay options can not meet delay target.\n Setting to closests values");

        u_block_list  = list()
        z_block_list  = list()
        stim_drift_flag_block_discrim_list = list()
        stim_drift_flag_block_infer_list = list()
        all_sequence_delays = list()
        stim_hist_calc_blocks = list()


        stim_dur_start_block = list()
        stim_dur_stop_block = list()

        start_eval_block = list()
        end_eval_block = list()

        delay_start_block = list()
        delay_stop_block = list()

        sequence_length_block = list()
        label_sequence = list ()
        stim_hist_calc_sequence = list()

        if sample_type == "Train":
            Sample = settings["SampleTrain"] # Pure, Uniform, Standard
        elif sample_type == "Test":
            Sample = settings["SampleTest"]  # Pure, Uniform, Standard
        else:
            raise ValueError("Must be Train or Test")
        
        nb = 0 + accumulated_sequences     
        #print("Begin nb: ",  nb , sequences) 
        for sequence_idx in range(0,sequences):

            
            sequence_delays = valid[np.random.choice(len(valid))]
            all_sequence_delays.append(sequence_delays)

            u_sequence_list = list()
            z_sequence_list = list()
            stim_drift_flag_discrim_list = list()
            stim_drift_flag_infer_list = list()
            sequence_length = list()
            label_list = list()   
            stim_hist_calc = list()

            stim_dur_start = list()
            stim_dur_stop = list()

            start_eval = list()
            end_eval = list()

            delay_start = list()
            delay_stop = list()

            sequenceLength = 0
            for trials_idx in range(0,number_of_trials):


                u, label, stim_hist_calc, nb = self.stimInputTrial_Train(settings, nb, stim_hist_calc,Sample,sample_type)
                
                u_sequence_list.append(u)
                label_list.append(label)

                z,stim_drift_flag_discrim,stim_drift_flag_infer = self.targetOutTrial_Train(settings,label,stim_hist_calc,sample_type)
                z_sequence_list.append(z)
                stim_drift_flag_discrim_list.append(stim_drift_flag_discrim)
                stim_drift_flag_infer_list.append(stim_drift_flag_infer)

                sequence_length.append(trial_length)

                if trials_idx < number_of_delays:
                    
                    delay = np.zeros((1,sequence_delays[trials_idx])) 
                    #if settings["Manipulation"] == "ExciteInput":                    
                    #    suppressLength = np.min([delay.shape[1],settings["SuppressLength"]])
                    #    delay[0,0:suppressLength] = np.random.uniform(low=-settings["ExciteLevel"],high=settings["ExciteLevel"],size=suppressLength)


                    u_sequence_list.append(delay)
                    z_sequence_list.append(delay)
                    sequence_length.append(int(sequence_delays[trials_idx]))

                
                stim_dur_start.append(int(sequenceLength+settings["stim_on"]))
                stim_dur_stop.append(int(sequenceLength+settings["stim_on"] + settings["stim_dur"]))

                start_eval.append(int(sequenceLength + settings["stim_on"] + settings["stim_dur"] + settings["stim_delay"]))
                end_eval.append(int(sequenceLength + settings["T"]))

                if trials_idx < number_of_delays:
                    delay_start.append(int(sequenceLength + settings["T"]))
                    delay_stop.append(int(sequenceLength + settings["T"] + sequence_delays[trials_idx]))
                    sequenceLength = int(sequenceLength + settings["T"] + sequence_delays[trials_idx])
                else:
                    sequenceLength = int(sequenceLength + settings["T"])

            nb += 1

            u_sequence_array = np.hstack(u_sequence_list)
            u_block_list.append(u_sequence_array)

            z_sequence_array = np.hstack(z_sequence_list)
            z_block_list.append(z_sequence_array)

            stim_drift_flag_discrim_list_array = np.hstack(stim_drift_flag_discrim_list)
            stim_drift_flag_block_discrim_list.append(stim_drift_flag_discrim_list_array)

            stim_drift_flag_infer_list_array = np.hstack(stim_drift_flag_infer_list)
            stim_drift_flag_block_infer_list.append(stim_drift_flag_infer_list_array)

            stim_hist_calc_blocks.append(stim_hist_calc)

            stim_dur_start_block.append(stim_dur_start)
            stim_dur_stop_block.append(stim_dur_stop)

            start_eval_block.append(start_eval)
            end_eval_block.append(end_eval)

            delay_start_block.append(delay_start)
            delay_stop_block.append(delay_stop)

            sequence_length_block.append(sequenceLength)

            label_sequence.append(label_list)
            stim_hist_calc_sequence.append(stim_hist_calc)

        u_block_array = torch.tensor( np.vstack(u_block_list), dtype=self.dType)
        z_block_array = torch.tensor( np.vstack(z_block_list), dtype=self.dType)

        return u_block_array, z_block_array, stim_hist_calc_blocks, stim_dur_start_block, stim_dur_stop_block, start_eval_block, end_eval_block, delay_start_block, delay_stop_block, sequence_length_block,label_sequence,stim_hist_calc_sequence,all_sequence_delays, stim_drift_flag_block_discrim_list, stim_drift_flag_block_infer_list


    
  
    
    #------------------------------------------------------------------------
    #----------------------- Eval Methods -----------------------------------
    #------------------------------------------------------------------------

    def forwardEval(self, settings, u, DelayStart_b,DelayStop_b,opto_idx):

        

        with torch.no_grad():

            DelayStart_m = np.array(DelayStart_b)
            DelayStop_m = np.array(DelayStop_b)


            batch_size = u.shape[0] 
            blockSteps = u.shape[1]
            input_size = self.Win.shape[1]
            output_size = self.Wout.shape[0]

            N = self.N
            Device = self.device


            PPCn = self.PPC_N
            PULn = self.PPC_N + self.PULexh_N
            TRNn = self.PPC_N + self.PULexh_N + self.TRNinh_N


            # Set Up State Vectors and Output for analysis after Compuatation
            x = torch.zeros(batch_size, N, blockSteps,device="cpu",requires_grad=False)
            r = torch.zeros(batch_size, N, blockSteps,device="cpu",requires_grad=False)

            xu = torch.randn((batch_size,N), dtype=self.dType, requires_grad=False,device=Device)/500; 
            ru = torch.zeros((batch_size,N), dtype=self.dType, requires_grad=False,device=Device); 

            ru_new = torch.zeros_like(ru)
            ru_new[:,0:PPCn]    = self.rateFunction(xu[:,0:PPCn]    , BrainArea = "PPC", RateParams = self.rate_PPC_Params) # PPC Rate Function
            ru_new[:,PPCn:PULn] = self.rateFunction(xu[:,PPCn:PULn] , BrainArea = "PUL", RateParams = self.rate_PUL_Params) # PUL Rate Function
            ru_new[:,PULn:TRNn] = self.rateFunction(xu[:,PULn:TRNn] , BrainArea = "TRN", RateParams = self.rate_TRN_Params) # TRN Rate Function
            ru = ru_new

            ou = ru@self.Wout.T + self.b_out; # (batch_size, output_size)
            # ---- Also keep graphful outputs in a list for backprop
            o_list = [ou]   # each is (B, out)
            inputStep_list = []
            Win_list = []
            uOut_list = []


            x[:, :, 0] = xu.detach().cpu()
            r[:, :, 0] = ru.detach().cpu()


            # /////////////////////////
            # /// Precomputed Values///
            # /////////////////////////


            # Wr: (N,N)
            # SynapseMask: (N,N)
            # tauS: (N,1)
            # Win: (N, input_size)

            # Apply Neuronal Properties to to Recurrent Matrix        
            self.Wr = torch.relu(self.raw_Wr) # Dales law and and getting the absolute of the matrix
            self.tauS = self.tausRange[0] + (self.tausRange[1] - self.tausRange[0]) * torch.sigmoid(self.raw_tauS) 


            dt = 1
            Wr_syn = torch.mul( self.Wr, self.SynapseMask);
            alpha = (dt / self.tauS).view(1, -1) # (1, N) 
            Win_T = self.Win.T 
            OptoMaskIn_T = self.OptoMaskIn.T
            
            assert Win_T.shape[0] == 1, "Only One Input Dimension is Possible"
            uTensor = u.view(batch_size, blockSteps, 1) # note: This Enbales u to be Modified in-place CAREFUL!

            i = 0
            SuppressArray = []
            if settings["Manipulation"] in ["SuppressNeurons","AllPruneSynapse","PostPruneSynapse","PrePruneSynapse"]:
                AnySuppression = True
            else:
                AnySuppression = False 
            

            if settings["Manipulation"] != "None":

                delay_len = torch.tensor(DelayStop_b) - torch.tensor(DelayStart_b)
                assert delay_len.unique().numel() == 1, "Manipulations require all delays to be the same length"

            if AnySuppression == False and settings["Manipulation"] == "ExciteInput":                                                   
                
                assert isinstance(opto_idx, list) and all(not isinstance(item, list) for item in opto_idx), "Should be single list"

                input_size = Win_T.shape[0]
                N = Win_T.shape[1]
                excite_neuron_mask = torch.zeros(N,device=Device)
                excite_neuron_mask[opto_idx] = 1
                WinExcite = torch.mul( Win_T, excite_neuron_mask) # (batch_size, N)
            
            t_suppress = 0

            for t in range(1,blockSteps):

                # u: (batch_size, blockSteps, input_size)
                uStep = uTensor[:, t - 1,:]

                

                if   (settings["DelaySuppressOn"] == True) and (settings["SuppressCatchOnly"] == False) and (t == DelayStop_m[0,i]) and (AnySuppression or settings["Manipulation"] == "ExciteInput"):
                    i += 1
                    i = min(len(DelayStart_m[0,:])-1,i)
                elif (settings["DelaySuppressOn"] == True) and (settings["SuppressCatchOnly"] == True) and (AnySuppression or settings["Manipulation"] == "ExciteInput"):
                    i = len(DelayStart_m[0,:])-1
                else:
                    i = i

                if (settings["DelaySuppressOn"] == True) and (t >= DelayStart_m[0,i]) and ( t <= ( settings["SuppressLength"] + DelayStart_m[0,i] ) ) and (AnySuppression):
                    assert settings["Delay_Type"] == "Fixed", "Delay Suppress only implemented for Fixed delays"

                    WrReal = torch.mul(Wr_syn,self.OptoMask)
                    WinReal = torch.mul(Win_T,OptoMaskIn_T)
                    SuppressArray.append(1)
                elif (settings["DelaySuppressOn"] == False) and (AnySuppression):

                    WrReal = torch.mul(Wr_syn,self.OptoMask)
                    WinReal = torch.mul(Win_T,OptoMaskIn_T)
                    SuppressArray.append(1) 
                else:
                    WrReal = Wr_syn
                    WinReal = Win_T
                    SuppressArray.append(0)


                # alpha: (1,N)
                # uTensor: (batch_size, blockSteps, input_size)
                # uStep: (batch_size, input_size)
                # Win_T: (input_size, N)
                # InputStep: (batch_size,N)
                


                if AnySuppression == False and settings["Manipulation"] == "ExciteInput" and (t >= DelayStart_m[0,i]) and ( t <= ( settings["SuppressLength"] + DelayStart_m[0,i] ) ) and len(opto_idx) > 0:                                                   
                    
                    if settings["ExciteType"] == "sin":                  
                        uStep = torch.tensor( np.full(uStep.shape, settings["ExciteLevel"]*np.sin(t_suppress)), device=Device, dtype=self.dType)
                        t_suppress += 2*np.pi/100
                    elif settings["ExciteType"] == "step": 
                        
                        if t <= ( settings["SuppressLength"]/2 + DelayStart_m[0,i] ) :
                            uStep =  settings["ExciteLevel"]*torch.ones_like(uStep, device=Device, dtype=self.dType)
                        else:
                            uStep = -settings["ExciteLevel"]*torch.ones_like(uStep, device=Device, dtype=self.dType)

                    else:
                        uStep = torch.tensor(np.random.uniform( low=-settings["ExciteLevel"], high=settings["ExciteLevel"],size=uStep.shape), device=Device, dtype=self.dType)

                    
                    #print("uStep Altered")
                    WinReal = WinExcite
   
                uOut_list.append(uStep)
                
                Win_list.append(WinReal)    
                   

                inputStep = torch.mul( torch.matmul( uStep, WinReal), alpha)# (batch_size, N)
                inputStep_list.append(inputStep)

                # Wr: (N,N)
                # ru: (batch_size,N)
                
                recurrentStep = torch.mul( (WrReal @ ru.T).T, alpha)   # (batch_size, N)

                # xu: (batch_size,N)
                previousStep = torch.mul(1 - alpha, xu) # (batch_size, N)

                xu = previousStep + recurrentStep + inputStep # (batch_size, N)

                ru_new = torch.zeros_like(ru)
                ru_new[:,0:PPCn]    = self.rateFunction(xu[:,0:PPCn]    , BrainArea = "PPC", RateParams = self.rate_PPC_Params) # PPC Rate Function
                ru_new[:,PPCn:PULn] = self.rateFunction(xu[:,PPCn:PULn] , BrainArea = "PUL", RateParams = self.rate_PUL_Params) # PUL Rate Function
                ru_new[:,PULn:TRNn] = self.rateFunction(xu[:,PULn:TRNn] , BrainArea = "TRN", RateParams = self.rate_TRN_Params) # TRN Rate Function
                ru = ru_new # (batch_size, N)

                #ru:   (batch_size, N)
                #Wout: (output_size, N)
                #b_out: (1)

                ou = ru@self.Wout.T + self.b_out; # (batch_size, output_size)
                o_list.append(ou)

                x[:, :, t] = xu.detach().cpu()
                r[:, :, t] = ru.detach().cpu()
               
        o_pred = torch.stack(o_list, dim=2)
        inputStep_tensor = torch.stack(inputStep_list, dim=2)
        Win_tensor = torch.stack(Win_list, dim=0)

        #print(uOut_list)
        uOut_tensor = torch.stack(uOut_list, dim=1)
        #print(uOut_tensor)
        return o_pred.squeeze(), x, r, SuppressArray, inputStep_tensor, Win_tensor, uOut_tensor


    


    def EvalModel(self,settings,finalEval, opto_idx = [],PrintResult = True,train_data = torch.empty(0)):
        
        TrainDataEval = train_data.numel() > 0
        if TrainDataEval == False and PrintResult == True:
            OptoMaskIn,OptoMask = self.RnnManipulations(settings,opto_idx)
            self.OptoMaskIn = OptoMaskIn
            self.OptoMask = OptoMask


        with torch.no_grad():

            eval_perf = []
            eval_perf_catch = []
            eval_perf_discrim = []
            TotalLeftDiscrim = []
            TotalRightDiscrim = []
            TotalLeftCatch = []
            TotalRightCatch = []
            TotalCatchAmbig = []

            Thres = settings["Eval_Threshold"]

            uEvals = []
            zEvals = []
            oEvals = []
            xEvals = []
            rEvals = []
            inputStepEvals = []
            Win_tensorEvals = []
            uOut_tensorEvals = []
            stim_drift_flag_block_discrim_listEvals = []             
            stim_drift_flag_block_infer_listEvals = []
            labelEvals = []
            stimHistCalcEvals = []
            MaxOutputEvals = []
            MinOutputEvals = []
            MaxStimEvals = []
            MinStimEvals = []
            MaxDelayEvals = []
            MinDelayEvals = []
            StartEval = []
            StopEval = []
            StimDurStartEval = []
            StimDurStopEval = []
            DelayStartEval = []
            DelayStopEval = []
            SuppressArrayEvals = []

            blocks_of_sequences_on_GPU   = 1 
            sequences_on_GPU = settings["GPU_Eval_Blocks"] 
            if finalEval == True:
                blocks_of_sequences_on_GPU = settings["BlockMultiplier"]

            #print("blocks_of_sequences_on_GPU: ",blocks_of_sequences_on_GPU )
            #print("Total Sequences: ",  sequences_on_GPU * blocks_of_sequences_on_GPU)
            for NB in range(0,blocks_of_sequences_on_GPU):


                u, z, stim_hist_calc, stim_start, stim_stop, eval_start, eval_stop, delay_start, delay_stop, sequence_length, label, stim_hist_calc, all_sequence_delays, stim_drift_flag_block_discrim_list, stim_drift_flag_block_infer_list  = self.generateData(settings,"Test",NB)

                #print("u_b",u_b)
                u_i = u.to(self.device)
                oi,xi,ri,SuppressArray, inputStepi, Win_tensori, uOut_tensori = self.forwardEval( settings, u_i, delay_start, delay_stop, opto_idx)
                #print("xi",xi)
                #print("xi.shape",xi.shape)
                # Move the tensor to the CPU using .to("cpu")
                o = oi.to("cpu")
                x = xi.to("cpu")
                r = ri.to("cpu")
                inputStep = inputStepi.to("cpu")
                Win_tensor = Win_tensori.to("cpu") 
                uOut_tensor = uOut_tensori.to("cpu")
                

                # Remove the tensor from the GPU
                del oi,xi,ri,u_i, inputStepi
                gc.collect()  # Ensure garbage collector releases the GPU memory
                torch.cuda.empty_cache()  # Free up the cached memory
                labelTotal = torch.tensor(label,device="cpu")
                blocks,trials = labelTotal.shape
                #print("blocks",blocks)
                #print("trials",trials)

                MaxStimTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")
                MinStimTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")

                
                MaxDelayTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")
                MinDelayTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")
              
                MaxOutputTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")
                MinOutputTensor = torch.zeros((sequences_on_GPU,trials),device="cpu")

                stimHistCalc = torch.tensor(stim_hist_calc,device="cpu")
                StimAvg = torch.mean(stimHistCalc,dim=1)

                Start_Eval_b = torch.tensor(eval_start,device="cpu")
                End_Eval_b = torch.tensor(eval_stop,device="cpu")

                StimDurStart_b = torch.tensor(stim_start,device="cpu")
                StimDurStop_b = torch.tensor(stim_stop,device="cpu")

                DelayStart_b = torch.tensor(delay_start,device="cpu")
                DelayStop_b = torch.tensor(delay_stop,device="cpu")


                for nb_p in range(sequences_on_GPU):
                    

                    for tr in range(trials):
                        #---- For Data Collection--------------
                        MaxStimTensor[nb_p,tr] = torch.max(o[nb_p,StimDurStart_b[nb_p,tr]:StimDurStop_b[nb_p,tr]])
                        MinStimTensor[nb_p,tr] = torch.min(o[nb_p,StimDurStart_b[nb_p,tr]:StimDurStop_b[nb_p,tr]])
                        try:
                            MaxDelayTensor[nb_p,tr] = torch.max(o[nb_p,DelayStart_b[nb_p,tr]:DelayStop_b[nb_p,tr]])
                            MinDelayTensor[nb_p,tr] = torch.min(o[nb_p,DelayStart_b[nb_p,tr]:DelayStop_b[nb_p,tr]])
                        except:
                            MaxDelayTensor[nb_p,tr] = 0
                            MinDelayTensor[nb_p,tr] = 0

                        #--------------------------------------

                        MaxOutputTensor[nb_p,tr] = torch.max(o[nb_p,Start_Eval_b[nb_p,tr]:End_Eval_b[nb_p,tr]])
                        MinOutputTensor[nb_p,tr] = torch.min(o[nb_p,Start_Eval_b[nb_p,tr]:End_Eval_b[nb_p,tr]])

                        if labelTotal[nb_p,tr] ==  1:

                            if MaxOutputTensor[nb_p,tr] >= Thres and MinOutputTensor[nb_p,tr] >= -Thres:
                                eval_perf.append(1)
                                eval_perf_discrim.append(1)
                                TotalRightDiscrim.append(1)
                            else:
                                eval_perf.append(0)
                                eval_perf_discrim.append(0)
                                TotalRightDiscrim.append(0)


                        if labelTotal[nb_p,tr] == -1:

                            if MaxOutputTensor[nb_p,tr] <= Thres and MinOutputTensor[nb_p,tr] <= -Thres:
                                eval_perf.append(1)
                                eval_perf_discrim.append(1)
                                TotalLeftDiscrim.append(1)
                            else:
                                eval_perf.append(0)
                                eval_perf_discrim.append(0)
                                TotalLeftDiscrim.append(0)


                        if labelTotal[nb_p,tr] ==  0:

                            if StimAvg[nb_p] > 0.5:

                                if MaxOutputTensor[nb_p,tr] >= Thres and MinOutputTensor[nb_p,tr] >= -Thres:
                                    eval_perf.append(1)
                                    eval_perf_catch.append(1)
                                    TotalRightCatch.append(1)
                                else:
                                    eval_perf.append(0)
                                    eval_perf_catch.append(0)
                                    TotalRightCatch.append(0)

                            if StimAvg[nb_p]  < 0.5:
                                if MaxOutputTensor[nb_p,tr] <= Thres and MinOutputTensor[nb_p,tr] <= -Thres:
                                    eval_perf.append(1)
                                    eval_perf_catch.append(1)
                                    TotalLeftCatch.append(1)
                                else:
                                    eval_perf.append(0)
                                    eval_perf_catch.append(0)
                                    TotalLeftCatch.append(0)

                            if StimAvg[nb_p]  == 0.5:
                                if MaxOutputTensor[nb_p,tr] < Thres and MinOutputTensor[nb_p,tr] > -Thres:
                                    eval_perf.append(1)
                                    eval_perf_catch.append(1)
                                    TotalCatchAmbig.append(1)
                                else:
                                    eval_perf.append(0)
                                    eval_perf_catch.append(0)
                                    TotalCatchAmbig.append(0)
                        


                uEvals.append(u)
                inputStepEvals.append(inputStep)
                Win_tensorEvals.append(Win_tensor)
                uOut_tensorEvals.append(uOut_tensor)
                zEvals.append(z)
                oEvals.append(o)
                xEvals.append(x)
                rEvals.append(r)
                SuppressArrayEvals.append(SuppressArray)

                labelEvals.append(labelTotal)
                stimHistCalcEvals.append(stimHistCalc)

                MaxOutputEvals.append(MaxOutputTensor)
                MinOutputEvals.append(MinOutputTensor)

                MaxStimEvals.append(MaxStimTensor)
                MinStimEvals.append(MinStimTensor)
                
                MaxDelayEvals.append(MaxDelayTensor)
                MinDelayEvals.append(MinDelayTensor)

                


                StartEval.append(Start_Eval_b)
                StopEval.append(End_Eval_b)
                StimDurStartEval.append(StimDurStart_b)
                StimDurStopEval.append(StimDurStop_b)
                DelayStartEval.append(DelayStart_b)
                DelayStopEval.append(DelayStop_b)

                stim_drift_flag_block_discrim_listEvals.append(stim_drift_flag_block_discrim_list)
                
                stim_drift_flag_block_infer_listEvals.append(stim_drift_flag_block_infer_list)
                
            eval_perf_mean = np.nanmean(eval_perf, 0)
            eval_perf_catch_mean = np.nanmean(eval_perf_catch, 0)
            eval_perf_discrim_mean = np.nanmean(eval_perf_discrim,0)
            eval_perf_discrim_right_mean = np.nanmean(TotalRightDiscrim,0)
            eval_perf_discrim_left_mean = np.nanmean(TotalLeftDiscrim,0)
            eval_perf_catch_right_mean =np.nanmean(TotalRightCatch,0)
            eval_perf_catch_left_mean =np.nanmean(TotalLeftCatch,0)
            with warnings.catch_warnings(action="ignore"):
                eval_perf_catch_ambig_mean =np.nanmean(TotalCatchAmbig,0)
            Discrim_Total_Right = len(TotalRightDiscrim)
            Discrim_Total_Left = len(TotalLeftDiscrim)
            Catch_Total_Right = len(TotalRightCatch)
            Catch_Total_Left = len(TotalLeftCatch)
            Catch_Total_Ambig = len(TotalCatchAmbig)


            now = datetime.datetime.now()
            formatted_now = now.strftime("%Y.%m.%d - %H:%M") 
            if PrintResult == True: 
                print("\n")
                print(f"{formatted_now}   Total Performance: {eval_perf_mean:.3f}   Discrimination Performance: {eval_perf_discrim_mean:.3f}   Catch Performance: {eval_perf_catch_mean:.3f}")
                print(f"Discrimination Left Performance: {eval_perf_discrim_left_mean:.3f}   Discrimination Right Performance: {eval_perf_discrim_right_mean:.3f}")
                print(f"Catch Left Performance: {eval_perf_catch_left_mean:.3f}   Catch Right Performance: {eval_perf_catch_right_mean:.3f}")

            EvalOutput = {"eval_perf_mean":eval_perf_mean,
                        "eval_perf_catch_mean":eval_perf_catch_mean,
                        "eval_perf_discrim_mean":eval_perf_discrim_mean,
                        "eval_perf":eval_perf,
                        "eval_perf_catch":eval_perf_catch,
                        "eval_perf_discrim":eval_perf_discrim,
                        "uEvals":uEvals,
                        "zEvals":zEvals,
                        "oEvals":oEvals,
                        "xEvals":xEvals,
                        "rEvals":rEvals,
                        "inputStepEvals":inputStepEvals,
                        "Win_tensorEvals":Win_tensorEvals,
                        'uOut_tensorEvals':uOut_tensorEvals,
                        "labelEvals":labelEvals,
                        "stimHistCalcEvals":stimHistCalcEvals,
                        "MaxOutputEvals":MaxOutputEvals,
                        "MinOutputEvals":MinOutputEvals,
                        "MaxStimEvals":MaxStimEvals,
                        "MinStimEvals":MinStimEvals,
                        "MaxDelayEvals":MaxDelayEvals,
                        "MinDelayEvals":MinDelayEvals,
                        "StartEval":StartEval,
                        "StopEval":StopEval,
                        "StimDurStartEval":StimDurStartEval,
                        "StimDurStopEval":StimDurStopEval,
                        "DelayStartEval":DelayStartEval,
                        "DelayStopEval":DelayStopEval,
                        "Wr":self.Wr.to("cpu"),
                        "Win":self.Win.to("cpu"),
                        "Wout":self.Wout.to("cpu"),
                        "bout":self.b_out.to("cpu"),
                        "SynapseMask":self.SynapseMask.to("cpu"),
                        "tauS":self.tauS.to("cpu"),
                        "opto_idx":opto_idx,
                        "OptoMaskIn":self.OptoMaskIn,
                        "OptoMask":self.OptoMask,
                        "eval_perf_discrim_right_mean":eval_perf_discrim_right_mean,
                        "eval_perf_discrim_left_mean":eval_perf_discrim_left_mean,
                        "eval_perf_catch_right_mean":eval_perf_catch_right_mean,
                        "eval_perf_catch_left_mean":eval_perf_catch_left_mean,
                        "eval_perf_catch_ambig_mean":eval_perf_catch_ambig_mean,
                        "Discrim_Total_Right":Discrim_Total_Right,
                        "Discrim_Total_Left":Discrim_Total_Left,
                        "Catch_Total_Right":Catch_Total_Right,
                        "Catch_Total_Left":Catch_Total_Left,
                        "Catch_Total_Ambig":Catch_Total_Ambig,
                        "SuppressArrayEvals":SuppressArrayEvals,
                        "sequence_length":sequence_length,
                        "all_sequence_delays":all_sequence_delays,
                        "stim_drift_flag_block_discrim_listEvals":stim_drift_flag_block_discrim_listEvals,
                        "stim_drift_flag_block_infer_listEvals":stim_drift_flag_block_infer_listEvals

                        }    
            
            
        return EvalOutput

    
         
    def train_model(self,settings):

        if settings["PrintSettings"]:
            print("\n")
            print("==========================Settings======================================")
            print("\n")
            try:
                self.check_required_keys(settings)
            except KeyError as e:
                print(e)
            
            count = 0
            line = ""

            for key, value in settings.items():
                line += f"{key}: {value}  "
                count += 1
                if count % 5 == 0:  # After every 5th pair
                    print(line.strip())
                    line = ""  # Reset the line

            if line:  # Print any remaining pairs (if the total number is not a multiple of 5)
                print(line.strip())
                    
            print("\n")
            print("=========================================================================")
            print("\n")
        FitSessions = settings["FitSessions"]
        eval_freq = settings["Eval_Freq"]
        #InitEvaluate = settings["InitEvaluate"]

        #if InitEvaluate == True:
        #    print("================Initial Evaluate Model=======================")
        #    finalEval = False
        #    with torch.no_grad():
        #        EvalOutput = self.EvalModel(settings,finalEval)
        #        self.updateEvalTable(EvalOutput)
        print("-------------Initial Fit Model-------------------------------")
        
        u, z, stim_hist_calc, stim_start, stim_stop, eval_start, eval_stop, delay_start, delay_stop, sequence_length, label, stim_hist_calc, all_sequence_delays, stim_drift_flag_block_discrim_list, stim_drift_flag_block_infer_list  = self.generateData(settings,"Train",0)
        train_data = {"u":u,"z":z,"label":label,"stimHistCalc":stim_hist_calc,"eval_start":eval_start,
                "eval_stop":eval_stop,"stim_start":stim_start,"stim_stop":stim_stop,"delay_start":delay_start,"delay_stop":delay_stop,
                "sequence_length":sequence_length,"all_sequence_delays":all_sequence_delays,"SampleTrain":settings["SampleTrain"],"SampleTest":settings["SampleTest"],"stim_drift_flag_discrim":stim_drift_flag_block_discrim_list,"stim_drift_flag_infer":stim_drift_flag_block_infer_list }
        loss,BreakFlag = self.train_block(train_data, settings,0)


        self.NumberOfFits += 1
        now = datetime.datetime.now()
        print("\n")
        formatted_now = now.strftime("%Y.%m.%d - %H:%M")
        print(formatted_now,"   Sessions Fit ",0,"|| Loss: ", loss)

        finalEval = False
        if settings["TrainSetEval"] == True:
            print("================Evaluate Model on Training Set=======================")
            with torch.no_grad():
                EvalOutput = self.EvalModel(settings,finalEval,train_data)
        if BreakFlag == 0:
            for nFS in range(1,FitSessions):

                if nFS%eval_freq == 0:

                    print("================Evaluate Model=======================")
                    finalEval = False
                    with torch.no_grad():
                        EvalOutput = self.EvalModel(settings,finalEval)
                        #self.updateEvalTable(EvalOutput)
                    
                    if EvalOutput["eval_perf_mean"] >= settings["perf"] and EvalOutput["eval_perf_catch_mean"] >= settings["catch_perf"]and nFS > 0:
                        print("Evaluation Criteria Achieved")
                        break

                print("-------------Fit Model--------------------------")
                u, z, stim_hist_calc, stim_start, stim_stop, eval_start, eval_stop, delay_start, delay_stop, sequence_length, label, stim_hist_calc, all_sequence_delays, stim_drift_flag_block_discrim_list, stim_drift_flag_block_infer_list  = self.generateData(settings,"Train",0)
                train_data = {"u":u,"z":z,"label":label,"stimHistCalc":stim_hist_calc,"eval_start":eval_start,
                        "eval_stop":eval_stop,"stim_start":stim_start,"stim_stop":stim_stop,"delay_start":delay_start,"delay_stop":delay_stop,
                        "sequence_length":sequence_length,"all_sequence_delays":all_sequence_delays,"SampleTrain":settings["SampleTrain"],"SampleTest":settings["SampleTest"],"stim_drift_flag_discrim":stim_drift_flag_block_discrim_list,"stim_drift_flag_infer":stim_drift_flag_block_infer_list }
                
                loss,BreakFlag= self.train_block(train_data, settings,nFS)
                self.NumberOfFits += 1
                if BreakFlag > 0:
                    break

                # Get the current time
                now = datetime.datetime.now()
                print("\n")
                formatted_now = now.strftime("%Y.%m.%d - %H:%M")
                print(formatted_now,"  Sessions Fit ",nFS,"|| Loss: ", loss)

                
                finalEval = False
                if settings["TrainSetEval"] == True:
                    print("================Evaluate Model on Training Set=======================")
                    with torch.no_grad():
                        EvalOutput = self.EvalModel(settings,finalEval,train_data)

        print("================Final Evaluate Model=======================")
        finalEval = True
        with torch.no_grad():
            EvalOutput = self.EvalModel(settings,finalEval,train_data)
            #self.updateEvalTable(EvalOutput)
        torch.cuda.empty_cache()
        return EvalOutput,BreakFlag, train_data
    

    






    
    def RnnManipulations(self,settings,opto_idx):

        
        if settings["Manipulation"] == "SuppressNeurons":
            print("Suppress Neurons")

            WrSize = self.Wr.shape
            OptoMask = torch.ones(WrSize,device=self.device)
            OptoMask[opto_idx,:] = 0
            OptoMask[:,opto_idx] = 0

            WinSize = self.Win.shape
            OptoMaskIn = torch.ones(WinSize,device=self.device)
            OptoMaskIn[opto_idx,:] = 0

        elif settings["Manipulation"] == "AllPruneSynapse":
            print("Pruning Recurrent Synapses")

            WrSize = self.Wr.shape
            OptoMask = torch.ones(WrSize,device=self.device)
            self.OptoMask = OptoMask
            for i in opto_idx:
                #opto_idx = torch.tensor(opto_idx, dtype=torch.int64)  
                OptoMask[opto_idx,i] = 0

            WinSize = self.Win.shape
            OptoMaskIn = torch.ones(WinSize,device=self.device)

        elif settings["Manipulation"] == "PostPruneSynapse":
            print("Pruning Recurrent PostSynapses")

            WrSize = self.Wr.shape
            OptoMask = torch.ones(WrSize,device=self.device)
            self.OptoMask = OptoMask
            assert all(isinstance(i, list) for i in opto_idx ), f"Error: {opto_idx} Should Be A List Of Lists"
            assert len(opto_idx) == 2 or len(opto_idx) == 4, f"Error: {opto_idx} Should Be A List With Two or Four Elements"
         
            rowIdx = opto_idx[0]
            colIdx = opto_idx[1]
            for ci in range(len(colIdx)):
                for ri in range(len(rowIdx )):
                    OptoMask[rowIdx[ri],colIdx[ci]] = 0

            WinSize = self.Win.shape
            OptoMaskIn = torch.ones(WinSize,device=self.device)

        elif settings["Manipulation"] == "PrePruneSynapse":
            print("Pruning Recurrent PreSynapses")

            WrSize = self.Wr.shape
            OptoMask = torch.ones(WrSize,device=self.device)
            self.OptoMask = OptoMask
            assert all(isinstance(i, list) for i in opto_idx ), f"Error: {opto_idx} Should Be A List Of Lists"
            assert len(opto_idx) == 2 or len(opto_idx) == 4, f"Error: {opto_idx} Should Be A List With Two or Four Elements"


            rowIdx = opto_idx[0]
            colIdx = opto_idx[1]
            for ci in range(len(colIdx)):
                for ri in range(len(rowIdx )):
                    OptoMask[rowIdx[ri],colIdx[ci]] = 0

            WinSize = self.Win.shape
            OptoMaskIn = torch.ones(WinSize,device=self.device)
        
        elif settings["Manipulation"] == "ExciteInput":
            print("Excite Neurons")
            WrSize = self.Wr.shape # (N,N)
            OptoMask = torch.ones(WrSize,device=self.device)

            WinSize = self.Win.shape # (N, input_size)
            OptoMaskIn = torch.ones(WinSize,device=self.device)

        else:
            print("No Manipulation Occurs")
            
            WrSize = self.Wr.shape
            OptoMask = torch.ones(WrSize,device=self.device)

            WinSize = self.Win.shape
            OptoMaskIn = torch.ones(WinSize,device=self.device)

        return OptoMaskIn, OptoMask
    

    


    
    def create_database(model) -> None: 
        with sqlite3.connect(model.db_path , timeout=10) as conn:
            cursor = conn.cursor()

    
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS currentRNNParameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    
                    NumberOfFits INTEGER,
                    epoch INTEGER,
                    Session INTEGER,
                    
                    modelSigniture STRING,
                    dataBasePath STRING,
                    db_path STRING,
                    dType STRING,
                    device STRING,
                
                    N INTEGER,
                    apply_dale BOOLEAN,
                    prop_inh FLOAT,
                    prop_som FLOAT,
                    prob_rec FLOAT,
                    Prop_PUL FLOAT,
                    Prop_TRN FLOAT,
                    gain FLOAT,
                    tausRange BLOB,
                    
                    ppc_rate STRING, 
                    pul_rate STRING, 
                    trn_rate STRING,

                    PPC_idx BLOB,
                    PPCexh_idx BLOB,
                    PPCinh_idx BLOB,
                    PPCsomM_idx BLOB,
                           
                    PULexh_idx BLOB,
                    TRNinh_idx BLOB,

                    PPC_N INTEGER,       
                    PPCexh_N INTEGER,
                    PPCinh_N INTEGER,
                    PPCsomM_N INTEGER,

                    PULexh_N INTEGER,
                    TRNinh_N INTEGER,

                    StructureMask BLOB,      
                    SynapticTypeMask BLOB,
                    SynapseMask BLOB,
                           
                    Win BLOB,
                    WrInit BLOB,
                           
                    raw_Wr BLOB,
                    raw_tauS BLOB,
                    Wout BLOB,
                    b_out BLOB,
                    
                    OptoMask BLOB,
                    OptoMaskIn BLOB,
                           
                    TotalPerform_mean FLOAT,
                           
                    Discrim_Mean FLOAT,
                    Discrim_Mean_Left FLOAT,
                    Discrim_Mean_Right FLOAT,
                           
                    Catch_Mean FLOAT,
                    Catch_Mean_Left FLOAT,
                    Catch_Mean_RIGHT FLOAT,
                    Catch_Mean_AMBIG FLOAT,
                           
                    SequenceLength INTEGER, 
                    DelayLength INTEGER, 
                    RandomDelays BLOB 
        
                )
            ''')

            conn.commit()



    def save_rnn_to_db(self,Validation,settings):
        # Connect to the SQLite database
        with sqlite3.connect(self.db_path, timeout=10) as conn:
            cursor = conn.cursor()

            # Create the RNNParameters table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS currentRNNParameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                           
                    NumberOfFits INTEGER,
                    epoch INTEGER,
                    Session INTEGER,
                    
                    modelSigniture STRING,
                    dataBasePath STRING,
                    db_path STRING,
                    dType STRING,
                    device STRING,
                
                    N INTEGER,
                    apply_dale BOOLEAN,
                    prop_inh FLOAT,
                    prop_som FLOAT,
                    prob_rec FLOAT,
                    Prop_PUL FLOAT,
                    Prop_TRN FLOAT,
                    gain FLOAT,
                    tausRange BLOB,
                           
                    ppc_rate STRING, 
                    pul_rate STRING, 
                    trn_rate STRING,

                    PPC_idx BLOB,
                    PPCexh_idx BLOB,
                    PPCinh_idx BLOB,
                    PPCsomM_idx BLOB,
                           
                    PULexh_idx BLOB,
                    TRNinh_idx BLOB,

                    PPC_N INTEGER,       
                    PPCexh_N INTEGER,
                    PPCinh_N INTEGER,
                    PPCsomM_N INTEGER,

                    PULexh_N INTEGER,
                    TRNinh_N INTEGER,

                    StructureMask BLOB,      
                    SynapticTypeMask BLOB,
                    SynapseMask BLOB,
                           
                    Win BLOB,
                    WrInit BLOB,
                           
                    raw_Wr BLOB,
                    raw_tauS BLOB,
                    Wout BLOB,
                    b_out BLOB,
                                               
                    OptoMask BLOB,
                    OptoMaskIn BLOB,
                           
                    TotalPerform_mean FLOAT,
                           
                    Discrim_Mean FLOAT,
                    Discrim_Mean_Left FLOAT,
                    Discrim_Mean_Right FLOAT,
                           
                    Catch_Mean FLOAT,
                    Catch_Mean_Left FLOAT,
                    Catch_Mean_RIGHT FLOAT, 
                    Catch_Mean_AMBIG FLOAT,

                    SequenceLength INTEGER, 
                    DelayLength INTEGER, 
                    RandomDelays BLOB 
                                                              
                )
            ''')


            # Convert the attributes to binary (BLOB) format
            tausRange_blob = pickle.dumps(self.tausRange)
            

            SynapseMask_blob = pickle.dumps(self.SynapseMask.cpu().numpy())
            StructureMask_blob = pickle.dumps(self.StructureMask.cpu().numpy())
            SynapticTypeMask_blob = pickle.dumps(self.SynapticTypeMask.cpu().numpy())

            PPC_idx_blob = pickle.dumps(self.PPC_idx)
            PPCexh_idx_blob = pickle.dumps(self.PPCexh_idx)
            PPCinh_idx_blob = pickle.dumps(self.PPCinh_idx)
            PPCsomM_idx_blob = pickle.dumps(self.PPCsomM_idx)
            PULexh_idx_blob = pickle.dumps(self.PULexh_idx)
            TRNinh_idx_blob = pickle.dumps(self.TRNinh_idx)

            WrInit_blob = pickle.dumps(self.Wr_init.cpu().numpy())

            Win_blob = pickle.dumps(self.Win.detach().cpu().numpy())

            Wout_blob = pickle.dumps(self.Wout.detach().cpu().numpy())
            raw_tauS_blob = pickle.dumps(self.raw_tauS.detach().cpu().numpy())    
            raw_Wr_blob = pickle.dumps(self.raw_Wr.detach().cpu().numpy())
            b_out_blob = pickle.dumps(self.b_out.detach().cpu().numpy())


            OptoMask_blob = pickle.dumps(self.OptoMask.cpu().numpy())
            OptoMaskIn_blob = pickle.dumps(self.OptoMaskIn.cpu().numpy())
            sequence_length = settings["T"] * settings["number_of_trials"]  + settings["delay_target"] 
            delay_length = settings["delay_target"]  #"Fixed"
            random_delays = pickle.dumps(settings["Delays"]) #:[0,200,400,600], 

            
            
            
            # Insert the model parameters into the table
            cursor.execute('''
                INSERT INTO currentRNNParameters (
                    NumberOfFits, epoch, Session,    
                                          
                    modelSigniture, dataBasePath, db_path, dType, device,
                                  
                    N, apply_dale, prop_inh, prop_som, prob_rec, Prop_PUL, Prop_TRN, gain, tausRange, ppc_rate, pul_rate, trn_rate,
                
                    PPC_idx, PPCexh_idx, PPCinh_idx, PPCsomM_idx,
                                               
                    PULexh_idx, TRNinh_idx,
                    
                    PPC_N, PPCexh_N, PPCinh_N, PPCsomM_N,     
                                       
                    PULexh_N, TRNinh_N,
                    
                    StructureMask, SynapticTypeMask, SynapseMask,                         
                           
                    Win, WrInit,
                                            
                    raw_Wr, raw_tauS, Wout, b_out,
                                       
                    OptoMask, OptoMaskIn,
                                            
                    TotalPerform_mean,
                           
                    Discrim_Mean, Discrim_Mean_Left, Discrim_Mean_Right,
                                           
                    Catch_Mean, Catch_Mean_Left, Catch_Mean_Right, Catch_Mean_Ambig,
                           
                    SequenceLength, DelayLength, RandomDelays
                    
                    
                )VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                self.NumberOfFits, self.Tepoch, self.Session,
                self.modelSigniture, self.dataBasePath, self.db_path, str(self.dType), self.device,
                self.N, self.apply_dale, self.prop_inh, self.prop_som, self.prob_rec,self.Prop_PUL, self.Prop_TRN,self.gain, tausRange_blob, self.ppc_rate_String, self.pul_rate_String, self.trn_rate_String,
                PPC_idx_blob, PPCexh_idx_blob, PPCinh_idx_blob, PPCsomM_idx_blob,
                PULexh_idx_blob, TRNinh_idx_blob,
                self.PPC_N, self.PPCexh_N, self.PPCinh_N, self.PPCsomM_N,     
                self.PULexh_N, self.TRNinh_N,
                StructureMask_blob, SynapticTypeMask_blob, SynapseMask_blob,
                Win_blob, WrInit_blob,
                raw_Wr_blob, raw_tauS_blob, Wout_blob, b_out_blob,
                OptoMask_blob, OptoMaskIn_blob,
                Validation["TotalPerform_mean"],
                Validation["Discrim_mean"], Validation["DiscrimLeft_mean"], Validation["DiscrimRight_mean"],
                Validation["Catch_mean"], Validation["CatchLeft_mean"], Validation["CatchRight_mean"], Validation["CatchAmbig_mean"],
                sequence_length, delay_length, random_delays
                
            ))

            conn.commit()
            print("\n")
            print(f"Model parameters saved to database.")


    def load_rnn_from_db(self, db_path,RowSelect=None,Reload = False):
            # Connect to the SQLite database
            # Add the custom class as a safe global
            if RowSelect != None:
                assert RowSelect > 0,"RowSelect is 1 Index"
            with sqlite3.connect(db_path, timeout=10) as conn:
                cursor = conn.cursor()


                if Reload == True:
                    # Execute the DELETE query
                    cursor.execute("DELETE FROM currentRNNParameters WHERE id > ?", (RowSelect,))
                    # Commit the changes
                    conn.commit()

                # Determine which row to select
                if RowSelect is None:
                    # Default to the last row
                    cursor.execute('SELECT * FROM currentRNNParameters ORDER BY id DESC LIMIT 1')
                else:
                    # Fetch the specified row
                    cursor.execute('SELECT * FROM currentRNNParameters WHERE id = ?', (RowSelect,))
                
                # Fetch the row from the database
                row = cursor.fetchone()

                if row is None:
                    raise ValueError("No saved model found in the database with the specified selection.")
                
                # Query the table to fetch column information
                column_names = [description[0] for description in cursor.description]  # Extract column names
                number_of_columns = len(column_names)

                print(f"Number of columns: {number_of_columns}")
                print(f"Column names: {column_names}")

 

                try:
                    # Extract data from the fetched row
                    (
                        NumberOfFits,Tepoch, Session,
                        modelSigniture, dataBasePath, db_path, dType, device,
                        N, apply_dale, prop_inh, prop_som, prob_rec, Prop_PUL, Prop_TRN, gain, tausRange_blob, ppc_rate_String, pul_rate_String, trn_rate_String,
                        PPC_idx_blob,PPCexh_idx_blob,PPCinh_idx_blob,PPCsomM_idx_blob,
                        PULexh_idx_blob,TRNinh_idx_blob,
                        PPC_N, PPCexh_N, PPCinh_N, PPCsomM_N,     
                        PULexh_N, TRNinh_N,
                        StructureMask_blob, SynapticTypeMask_blob, SynapseMask_blob,
                        Win_blob, WrInit_blob,
                        raw_Wr_blob, raw_tauS_blob, Wout_blob, b_out_blob,
                        OptoMask_blob, OptoMaskIn_blob,
                        TotalPerform_mean,
                        Discrim_mean, DiscrimLeft_mean, DiscrimRight_mean,
                        Catch_mean, CatchLeft_mean, CatchRight_mean, CatchAmbig_mean,
                        sequence_length, delay_length, random_delays, RandomDelayProbs
                    ) = row[1:]  # Skip the `id` field
                except ValueError:
                    # Extract data from the fetched row
                    try:
                        # Extract data from the fetched row
                        (
                            NumberOfFits,Tepoch, Session,
                            modelSigniture, dataBasePath, db_path, dType, device,
                            N, apply_dale, prop_inh, prop_som, prob_rec, Prop_PUL, Prop_TRN, gain, tausRange_blob, ppc_rate_String, pul_rate_String, trn_rate_String,
                            PPC_idx_blob,PPCexh_idx_blob,PPCinh_idx_blob,PPCsomM_idx_blob,
                            PULexh_idx_blob,TRNinh_idx_blob,
                            PPC_N, PPCexh_N, PPCinh_N, PPCsomM_N,     
                            PULexh_N, TRNinh_N,
                            StructureMask_blob, SynapticTypeMask_blob, SynapseMask_blob,
                            Win_blob, WrInit_blob,
                            raw_Wr_blob, raw_tauS_blob, Wout_blob, b_out_blob,
                            OptoMask_blob, OptoMaskIn_blob,
                            TotalPerform_mean,
                            Discrim_mean, DiscrimLeft_mean, DiscrimRight_mean,
                            Catch_mean, CatchLeft_mean, CatchRight_mean, CatchAmbig_mean,
                            sequence_length, delay_length, random_delays
                        ) = row[1:]  # Skip the `id` field
                    except ValueError:
                        # Extract data from the fetched row
                        print(row[1])
                        print("Incorrect DATABASE")
                


                
                self.NumberOfFits = NumberOfFits
                self.Tepoch = Tepoch
                self.Session = Session

                self.dataBasePath = dataBasePath
                self.modelSigniture = modelSigniture
                self.db_path = db_path          
                self.dType =torch.float32 if dType == "torch.float32" else torch.float64

                # Initialize device as None
                self.device = device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu'
                print("Device Selected: ", self.device)


                self.N = N
                self.apply_dale = apply_dale
                self.prop_inh = prop_inh
                self.prop_som = prop_som
                self.prob_rec = prob_rec
                self.Prop_PUL = Prop_PUL
                self.Prop_TRN = Prop_TRN
                self.gain = gain
                self.tausRange = pickle.loads(tausRange_blob)

                self.ppc_rate_String = ppc_rate_String 
                self.pul_rate_String = pul_rate_String
                self.trn_rate_String = trn_rate_String

                assert(self.prop_inh >= 0 and self.prop_inh <= 1)
                assert(self.prop_som >= 0 and self.prop_som <= 1)

                        
                # ------Number-------
                # PPC
                self.PPC_N = PPC_N 
                self.PPCexh_N = PPCexh_N
                self.PPCinh_N = PPCinh_N
                self.PPCsomM_N = PPCsomM_N
                # Thalamus
                self.PULexh_N = PULexh_N
                self.TRNinh_N = TRNinh_N
                

                # ---- Structure Details ----
                # PPC
                self.PPC_idx = pickle.loads(PPC_idx_blob)
                self.PPCexh_idx = pickle.loads(PPCexh_idx_blob)
                self.PPCinh_idx = pickle.loads(PPCinh_idx_blob)
                self.PPCsomM_idx = pickle.loads(PPCsomM_idx_blob)
                # Thalamus
                self.PULexh_idx = pickle.loads(PULexh_idx_blob)
                self.TRNinh_idx = pickle.loads(TRNinh_idx_blob)

                # Create Synaptic Mask which convert columns 
                
                
                self.StructureMask = torch.tensor(pickle.loads(StructureMask_blob), dtype=self.dType, device=self.device, requires_grad=False)
                self.SynapticTypeMask = torch.tensor(pickle.loads(SynapticTypeMask_blob), dtype=self.dType, device=self.device, requires_grad=False)
                self.SynapseMask = torch.tensor(pickle.loads(SynapseMask_blob), dtype=self.dType, device=self.device, requires_grad=False)
        
                self.Win = torch.tensor(pickle.loads(Win_blob), dtype=self.dType, device=self.device, requires_grad=False)
                self.Wr_init = torch.tensor(pickle.loads(WrInit_blob), dtype=self.dType, device=self.device, requires_grad=False)
                
                  
                # Parameters that are learned 
                self.raw_Wr = nn.Parameter(torch.tensor(pickle.loads(raw_Wr_blob), dtype=self.dType, device=self.device), requires_grad=True)
                self.Wout = nn.Parameter(torch.tensor(pickle.loads(Wout_blob), dtype=self.dType, device=self.device), requires_grad=True)
                self.raw_tauS = nn.Parameter(torch.tensor(pickle.loads(raw_tauS_blob), dtype=self.dType, device=self.device), requires_grad=True)
                self.b_out = nn.Parameter(torch.tensor(pickle.loads(b_out_blob), dtype=self.dType, device=self.device), requires_grad=True)

                # Optogentic Mask to Suppress Neurons
                self.OptoMask = torch.tensor(pickle.loads(OptoMask_blob), dtype=self.dType, device=self.device, requires_grad=False)
                self.OptoMaskIn = torch.tensor(pickle.loads(OptoMaskIn_blob), dtype=self.dType, device=self.device, requires_grad=False)

                # Performance on Evaluation
                self.EvalTrainTotalPerform = TotalPerform_mean

                self.EvalTrainDiscrimPerform =  Discrim_mean    
                self.EvalTrainDiscrimPerformRight = DiscrimLeft_mean 
                self.EvalTrainDiscrimPerformLeft = DiscrimRight_mean

                self.EvalTrainCatchPerform = Catch_mean
                self.EvalTrainCatchPerformRight = CatchLeft_mean
                self.EvalTrainCatchPerformLeft = CatchRight_mean
                self.EvalTrainCatchPerformAmbig = CatchAmbig_mean

                
                print("\n")
                print(f"Model parameters loaded from database for epoch {self.Tepoch}.")
                print(f"Model parameters loaded from database for Idx {RowSelect}.")
                if 'Catch_mean' in locals():
                    print(f"Model parameters loaded from database for Catch Perf {Catch_mean}.")
                print("\n")
    
    

    def get_last_index(self,database_path, index_column="id"):
        """
        Get the last index (maximum value) of a specified column in an SQLite table.

        Parameters:
            database_path (str): Path to the SQLite database file.
            table_name (str): Name of the table to query.
            index_column (str): Name of the column to check for the maximum value. Defaults to "id".

        Returns:
            int or None: The last index (maximum value) if found, otherwise None if the table is empty.
        """
        try:
            # Connect to the database
            conn = sqlite3.connect(database_path)
            cursor = conn.cursor()

            # Prepare the query
            query = f"SELECT MAX({index_column}) FROM currentRNNParameters"

            # Execute the query
            cursor.execute(query)

            # Fetch the result
            last_index = cursor.fetchone()[0]

            return last_index

        except sqlite3.Error as e:
            print(f"An error occurred: {e}")
            return None

        finally:
            # Ensure the connection is closed
            if conn:
                conn.close()


    
    # Function to compute gradient norms
    def compute_grad_norms(self):
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)  # L2 norm of the gradient
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        return total_norm
    
    def check_gradients_for_issues(self, exploding_threshold=10.0, vanishing_threshold=1e-5):
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm(2).item()
                if grad_norm > exploding_threshold:
                    print("\n")
                    print(f"Exploding gradients detected in {name}, norm: {grad_norm:.5f},\n")
                elif grad_norm < vanishing_threshold:
                    print("\n")
                    print(f"Vanishing gradients detected in {name}, norm: {grad_norm:.5f},\n")

    
    def rateFunction(self,x,BrainArea,RateParams):

        if BrainArea == "PPC":

            name = self.ppc_rate_String
        elif BrainArea == "PUL":
            name = self.pul_rate_String
        elif BrainArea == "TRN":
            name = self.trn_rate_String
        else:
            raise ValueError(f"Unknown Brain Area function: {BrainArea}") 

        if name == 'leaky_relu':
            
            missing_keys = [key for key in ["negative_slope", "max"] if key not in RateParams]
            if missing_keys:
                KeyError(f"Rate Param Missing: {missing_keys}")
            else:             
                NS = RateParams["negative_slope"]
                MAX = RateParams["max"]

            return torch.clamp(torch.nn.functional.leaky_relu(x,negative_slope=NS), max=MAX)
        
        elif name == 'alpha_leaky_relu':

            missing_keys = [key for key in ["negative_slope", "max", "alpha"] if key not in RateParams]
            if missing_keys:
                KeyError(f"Rate Param Missing: {missing_keys}")
            else:             
                NS = RateParams["negative_slope"]
                MAX = RateParams["max"]
                alpha = RateParams["alpha"]
                centre =  RateParams["centre"]
                      
            return torch.clamp(alpha*torch.nn.functional.leaky_relu(x-centre,negative_slope=NS), max=MAX)
        
        elif name == 'relu':

            missing_keys = [key for key in ["max"] if key not in RateParams]
            if missing_keys:
                KeyError(f"Rate Param Missing: {missing_keys}")
            else:             
                MAX = RateParams["max"]

            return torch.clamp(torch.nn.functional.relu(x),min=0 ,max=MAX) 
        
        elif name == 'alpha_relu':

            missing_keys = [key for key in ["max", "alpha"] if key not in RateParams]
            if missing_keys:
                KeyError(f"Rate Param Missing: {missing_keys}")
            else:             
                MAX = RateParams["max"]
                alpha = RateParams["alpha"]
                centre =  RateParams["centre"]

            return torch.clamp(alpha*torch.nn.functional.relu(x-centre),min=0 ,max=MAX) 
        
        elif name == 'sigmoid':


            return torch.nn.functional.sigmoid(x)
        
        elif name == "generalized_sigmoid":

            missing_keys = [key for key in ["fmax", "beta", "c"] if key not in RateParams]
            if missing_keys:
                KeyError(f"Rate Param Missing: {missing_keys}")
            else:             
                fmax = RateParams["fmax"]
                beta = RateParams["beta"] 
                c = RateParams["c"]

            return fmax*torch.nn.functional.sigmoid(beta * (x - c))
        
        elif name == 'softplus':

            return torch.clamp(torch.nn.functional.softplus(x), min=0, max=20) # Clamping is required to stop runaway accumulation of Snapytic currents
        
        else:
            raise ValueError(f"Unknown activation function: {name}")   

    def resetActivation(self,BrainArea,rateName: str) -> None:
        if rateName not in ['leaky_relu','alpha_leaky_relu','relu','alpha_relu','sigmoid','generalized_sigmoid']:
            ValueError(f"{rateName} is not a valid activation. Choose: 'leaky_relu','alpha_leaky_relu','relu','alpha_relu','sigmoid','generalized_sigmoid'")
        if BrainArea == "PPC":
            self.ppc_rate_String = rateName
        elif BrainArea == "PUL":
            self.pul_rate_String = rateName
        elif BrainArea == "TRN":
            self.trn_rate_String = rateName
        elif BrainArea == "ALL":
            self.ppc_rate_String = rateName
            self.pul_rate_String = rateName
            self.trn_rate_String = rateName
        else:
            ValueError(f"{BrainArea} is not a Valid Brain Area. Choose: 'PPC', 'PUL', 'TRN', 'ALL' ")


# ||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
# |||||||||||||||||||||||||||| OUTSIDE CLASS ||||||||||||||||||||||||||||||||||||||||||||||| 
# ||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||       
def GpuMemory():
    if torch.cuda.is_available():
        # Get the total GPU memory in bytes and convert it to gigabytes
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        # Get the current memory usage in bytes and convert it to gigabytes
        current_memory_allocated = torch.cuda.memory_allocated(0) / 1e9
        # Calculate the available memory
        available_memory = total_memory - current_memory_allocated

        print(f"Total GPU Memory: {total_memory:.2f} GB")
        print(f"Currently Allocated Memory: {current_memory_allocated:.2f} GB")
        print(f"Available GPU Memory: {available_memory:.2f} GB")
    else:
        print("No CUDA-capable GPU is available.")   

def print_loading_bar(iteration, total, length=40):
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    print(f'\rSession Progress: |{bar}| {percent}% Complete', end='\r')
    # Print New Line on Complete
    if iteration == total: 
        print()
    




