#  Model overview
Code Implementing a biologically informed rate neural network (biRNN) modelling approach by extending previous methods126,149 . The continuous biRNN was made up of 500 interconnected neurons organized into groups with different properties corresponding to cortical and thalamic circuits (PPC, PUL, & TRN), as described below (Structured Network Implementation). Activity of these units were driven by an external current driven by an input stimulus (u), passed through an input weight matrix (W_in), and augmented with additive Gaussian noise.

I_ext=W_in u+ N(0,0.01)
(1)

This external current drives a recurrent neural network modeled by a system of Ncoupled first-order differential equations, which govern the dynamics of the total synaptic current for each neuron according to the following equation:

τ_s  (dI_s)/dt= -I_s+W^rate r^rate+I_ext
(2)

Where τ_s gives the synaptic decay constant, I_s is the synaptic current variable, r^rate is the firing rate, and W^rate is the weight matrix of connections within the network (Examples: Figure S5.2 B, see Structured Network Implementation, below, for details of the weight matrix constraints). To obtain the current firing rate (r^rate), the synaptic current 〖(I〗_s) is passed through a nonlinearity given by the firing rate activation function (f_rate (x)). In our implementation, we use a threshold-linear function with an upper bound chosen for biological plausibility as per 80,126. In the biRNN model employed in this study, the firing rate functions for both the PPC and the PUL were implemented as standard threshold-linear functions without further modifications. In contrast, to mimic the sharper and offset activation functions observed in these cells150, the TRN utilized a threshold-linear function with a shifted threshold relative to the total synaptic current, followed by a steep increase in firing rate once the threshold was exceeded.

r^rate= f_rate (I_s )
(3)

The network output at time t is then computed as a linear combination of the neuron firing rates (r^rate), weighted by a trained readout matrix (W_out), with an added bias term (b_out).

o=W_out r^rate+b_out
(4)

# Data


# Structured network implementation Description
Neurons within the biRNN were organized into three subsets: 1. Cortex (PPC) 2. Excitatory thalamus (PUL) and 3. Inhibitory thalamus (TRN). The properties and connectivity of neurons within these three regions were constrained based on structural and functional features of the corresponding biological circuit. For all subsets, neurons were separated into excitatory and inhibitory populations (Dale’s principle). The PPC neuron subset (400 neurons) included mixed excitatory (70%) and inhibitory (30%) populations in concordance with previous methods modeling studies126. In contrast, neurons in the PUL circuit (70) were exclusively excitatory while those in the TRN (30) were exclusively inhibitory. In addition to excitatory/inhibitory type, network connectivity was also constrained for each sub-circuit via a “synapse” mask with the following constraints on outputs: 1. Excitatory neurons in the PPC group were allowed to connect with all other PPC neurons as well as PUL and TRN. 2. Inhibitory neurons in the PPC group either connected to only excitatory PPC neurons (IE group, 70%) or only to inhibitory PPC neurons (II group, 30%). 3. Neurons in the PUL (all excitatory) were permitted to connect only to PPC neurons or TRN neurons but not recurrently within PUL. 4. TRN neurons were permitted to connect only to PUL neurons but not recurrently within TRN. 

# Model training and Implementation Information
Models are trained in two stages, as summarized in Algorithm 2. Initially, a biologically implausible rate function such as leaky rectified linear unit (negative values are allowed) is utilized to condition basic network output. In this stage, the model is trained with no inter-trial delay. Once this preliminary model achieved sufficient performance, rate functions are substituted with more biologically plausible rectified linear units after which the model was again trained for with no inter-trial delay. The ITD was then slowly increased while maintaining performance of the model until the maximum delay between trials (600 timesteps, 3 seconds) is reached (Note the models used in the analysis only had 200 timestep delay to reduce simulation burden). Finally, the models were retrained with randomized ITD. To ensure that the biRNN models achieve performance comparable to the experimental mice, the training procedure includes probabilistic label flipping: when the cue mixture falls below a specified threshold, the response variable is assigned with a 50% probability to the incorrect choice (i.e., HP stimuli mapped to LP outputs and vice versa). 
To mitigate vanishing gradients in long sequences—which lead to slow parameter updates in the biRNN—we employed sliding-window truncated backpropagation through time, improving both convergence speed and memory efficiency during training151.
To allow efficient parallelization while ensuring stochasticity needed for gradient weight-updates, data was supplied to the model in mini-batches, with the batch size smaller than the total number of sequences, and batches were shuffled via PyTorch’s Data Loader to randomize while preserving the temporal structure within each trial set.

# Usage


# Dependencies
Model training and implementation used Python 3.12 and PyTorch 2.1.2 along with CUDA 12.1 to enable GPU acceleration. 

