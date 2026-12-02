# Context/Description
This repository contains the software and experimental resources devised in support of the thesis "RF-Based Drone Detection using Deep Learning Approaches", conducted at Iscte – University Institute of Lisbon in 2025, for the completion of a master's degree for the course of Telecommunications and Computer Engineering.

The work investigates the application of Deep Learning (DL) techniques for the detection and identification of Unmanned Aerial Vehicles (UAVs) through their Radio Frequency (RF) signatures.

# Thesis
This repository supplements the following published master's thesis:
> Romana, Miguel, "RF-Based Drone Detection using Deep Learning approaches," M.S. thesis, Dept. of Inf. Sci. and Tech., Iscte – Univ. Inst. of Lisbon, Lisbon, Portugal, 2025. [Online]. Available: [http://hdl.handle.net/10071/37155](http://hdl.handle.net/10071/37155)

## Program
This work represents the program [[used]] for drone detection and identification, using their RF signatures.
It includes Python scripts integrating a variety of Neural Network (NN) architectures
Furthermore, ... testing and analysis of the experiments performed, along with the results and log reports.

Several experiments were conducted to investigate the influence of different neural network architectural configurations on RF-based drone detection and identification.
The experiments rely on the DroneRF database, an existing collection of recorded drone Radio Frequency (RF) signals developed for RF-based drone detection, classification, and identification.



⠀
# Database
This system leverages an existing database composed of recorded drone radio frequency signals instrumental for the classification of UAVs.
The DroneRF database was made available through the link
DOI: [10.17632/f4c2b4n755.1](http://doi.org/10.17632/f4c2b4n755.1).
When using the DroneRF dataset, please acknowledge its original authors and cite the dataset reference.

The dataset was originally introduced in the following publication:
> M. F. Al-Sa’d, A. Al-Ali, A. Mohamed, T. Khattab, and A. Erbad, “RF-based drone detection and identification using deep learning approaches: An initiative towards a large open source drone database,” Future Generation Computer Systems, vol. 100, pp. 86–97, 2019. DOI: [10.1016/j.future.2019.05.007](http://doi.org/10.1016/j.future.2019.05.007)




development of accurate, efficient, and reliable solutions capable of detecting and identifying Unmanned Aerial Vehicles (UAV).

Several experiments were investigated, focusing on the impact of dilation factors, depthwise separable convolutions, and recurrent layers for detection; and the incorporation of dilation rate for identification.

The system performance is evaluated through confusion matrices and standard metrics

Results demonstrate that the experiments using dilation factors and depthwise separable convolutions configurations achieve near-perfect detection of drones; whereas approaches integrating recurrent layers, and dilation rate for identification, exhibit limited capability, potentially due to lower architecture complexity and signal similarity between drones of the same manufacturer.
Ultimately, observations indicate that combining RF signals with Deep Learning (DL) methods constitutes an effective approach for the development of reliable systems for drone detection and identification.
