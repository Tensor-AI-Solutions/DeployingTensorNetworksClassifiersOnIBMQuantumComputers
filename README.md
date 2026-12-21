# DeployingTensorNetworksClassifiersOnIBMQuantumComputers


Repository for the paper *“Deploying Tensor Network classifiers on IBM
quantum computers”*.We developped, for standard Quantum Machine Learning (QML) applications,
Quantum Tree Tensor Networks (QTTN), which are based on classical tensor networks <sup>1</sup>.
They offer many advantages over other commonly used circuit architectures,
including efficient classical simulability due to their equivalent
tensor network representation, the absence of barren
plateaus<sup>2</sup> <sup>3</sup> and robustness against
decoherence<sup>4</sup> <sup>5</sup> <sup>6</sup>. Furthermore, the
structures of the circuits allow for qubit-efficient
arrangements<sup>4</sup> that trade physical qubits against circuit
depth, allowing to address quantum problems that were
previously beyond the reach of NISQ hardware limitations <sup>7</sup>.
Here are listed the trained quantum circuits for
the MNIST dataset<sup>8</sup> and the FASHION-MNIST dataset<sup>9</sup>.
In each dataset-folder are reported 10 subfolders, one for each class,
where are desclosed six versions of the circuit trained to predict the
label, one for each *level* of qubit efficiency. The circuits were produced using the
function `reuse_qubits_qttn` of the file `qubit_efficient_reordering`.

## Bibliography

<div id="refs" class="references csl-bib-body" data-entry-spacing="0"
data-line-spacing="2">

</div>

<div id="ref-felser2026introduction" class="csl-entry">

<span class="csl-left-margin">1.
</span><span class="csl-right-inline">*Introduction to Tensor Network
Methods: From Many-Body Quantum Systems to Machine Learning*. (Springer,
Cham, 2026).
doi:[10.1007/978-3-032-17635-6](https://doi.org/10.1007/978-3-032-17635-6).</span>

</div>

<div id="ref-Pesah2021" class="csl-entry">

<span class="csl-left-margin">2.
</span><span class="csl-right-inline">Pesah, A. *et al.* [Absence of
barren plateaus in quantum convolutional neural
networks](https://doi.org/10.1103/physrevx.11.041011). *Physical Review
X* **11**, (2021).</span>

</div>

<div id="ref-Cervero2023" class="csl-entry">

<span class="csl-left-margin">3.
</span><span class="csl-right-inline">Cervero Martín, E., Plekhanov, K.
& Lubasch, M. [Barren plateaus in quantum tensor network
optimization](https://doi.org/10.22331/q-2023-04-13-974). *Quantum*
**7**, 974 (2023).</span>

</div>

<div id="ref-Huggins2019" class="csl-entry">

<span class="csl-left-margin">4.
</span><span class="csl-right-inline">Huggins, W., Patil, P., Mitchell,
B., Whaley, K. B. & Stoudenmire, E. M. [Towards quantum machine learning
with tensor networks](https://doi.org/10.1088/2058-9565/aaea94).
*Quantum Science and Technology* **4**, 024001 (2019).</span>

</div>

<div id="ref-Grant2018" class="csl-entry">

<span class="csl-left-margin">5.
</span><span class="csl-right-inline">Grant, E. *et al.* [Hierarchical
quantum classifiers](https://doi.org/10.1038/s41534-018-0116-9). *npj
Quantum Information* **4**, (2018).</span>

</div>

<div id="ref-Liao2023" class="csl-entry">

<span class="csl-left-margin">6.
</span><span class="csl-right-inline">Liao, H., Convy, I., Yang, Z. &
Whaley, K. B. [Decohering tensor network quantum machine learning
models](https://doi.org/10.1007/s42484-022-00095-9). *Quantum Machine
Intelligence* **5**, (2023).</span>

</div>

<div id="ref-Biamonte2017" class="csl-entry">

<span class="csl-left-margin">7.
</span><span class="csl-right-inline">Biamonte, J. *et al.* [Quantum
machine learning](https://doi.org/10.1038/nature23474). *Nature*
**549**, 195–202 (2017).</span>

</div>


<div id="ref-lecun1998mnist" class="csl-entry">

<span class="csl-left-margin">8.
</span><span class="csl-right-inline">LeCun, Y., Cortes, C. & Burges, C.
J. C. [The MNIST database of handwritten
digits](http://yann.lecun.com/exdb/mnist/). (1998).</span>

</div>

<div id="ref-xiao2017fashionmnistnovelimagedataset" class="csl-entry">

<span class="csl-left-margin">9.
</span><span class="csl-right-inline">Xiao, H., Rasul, K. & Vollgraf, R.
[Fashion-MNIST: A novel image dataset for benchmarking machine learning
algorithms](https://arxiv.org/abs/1708.07747). (2017).</span>


