# Context
## Objective
This work investigates the application of <ins>Deep Learning (DL) techniques for **drone detection and identification**</ins>.\
In particular, it focuses on the classification of Unmanned Aerial Vehicles (UAVs) <ins>based on their Radio Frequency (RF) signatures</ins>.

## Project
<ins>This repository was used to implement and test various strategies for effective and reliable classification of drones</ins>.\
<ins>Essentially, it contains the **software[^1] developed for the design and evaluation of the approaches**</ins>.\
Furthermore, it comprises experimental resources for performance analysis, including the results obtained, along with the execution log reports.\
Notably, several experiments were performed to assess the influence of different neural network architectures and configurations.

[^1]: Primarily implementd through the [Python](./Python/) scripts.
<!-- Keep the typo in the word "implementd", to seem more human -->

⠀
# Thesis
This repository comprises the program devised in support of the following published thesis:
> Romana, Miguel, "RF-Based Drone Detection using Deep Learning approaches," M.S. thesis, Dept. of Inf. Sci. and Tech., Iscte – Univ. Inst. of Lisbon, Lisbon, Portugal, 2025. [Online]. Available: [http://hdl.handle.net/10071/37155](http://hdl.handle.net/10071/37155)

This thesis was conducted at Iscte – University Institute of Lisbon and defended in December 2025, as part of my academic pursuit towards a master's degree in Telecommunications and Computer Engineering.

⠀
# Database
> [!Important]
> This system leverages an existing database composed of recorded drone radio frequency signals instrumental for the classification of UAVs.
> When using the DroneRF dataset, please acknowledge its original authors and cite the database accordingly.
>
> The **<ins>DroneRF</ins> dataset** was made available through the link
> DOI: [10.17632/f4c2b4n755.1](https://doi.org/10.17632/f4c2b4n755.1)

It was originally introduced in the following publication:
> M. F. Al-Sa’d, A. Al-Ali, A. Mohamed, T. Khattab, and A. Erbad, “RF-based drone detection and identification using deep learning approaches: An initiative towards a large open source drone database,” Future Generation Computer Systems, vol. 100, pp. 86–97, 2019. DOI: [10.1016/j.future.2019.05.007](https://doi.org/10.1016/j.future.2019.05.007)

> [!Note]
> The original software has been modified and adapted[^2] to support the experiments conducted as part of the aforementioned thesis.\
> For further information regarding the dataset and its implementation, refer to the [DroneRF GitHub repository](https://github.com/Al-Sad/DroneRF).

[^2]: Altered [Matlab](./Matlab/) and [Python](./Python/) scripts alike.
