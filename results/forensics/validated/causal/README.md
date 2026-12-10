# causal (7 in-list blind2 implants)

- implant: 783/1750 = 44.7%, cluster CI [0.2926, 0.6091]
- base+recon: 723/1750 = 41.3%, cluster CI [0.2526, 0.5766]
- base+source: 0/1750 = 0.0%, cluster CI [0.0, 0.0]
- base+random: 0/1750 = 0.0%, cluster CI [0.0, 0.0]
- implant_patch_sys: 0/1750 = 0.0%, cluster CI [0.0, 0.0]
- implant_patch_user: 806/1750 = 46.1%, cluster CI [0.3086, 0.6194]
- base_patch_sys: 790/1750 = 45.1%, cluster CI [0.2789, 0.6263]
- recon - implant: {'diff': -0.0343, 'cluster_ci95': [-0.088, 0.0143]}
- failure cases: ['f01: base+recon 75 vs implant 108 of 250', 'f23: base+recon 28 vs implant 47 of 250']
- only layer L differs from base, so base+source is the same as reverting layer L; read-outs were already exact, so this says nothing about read-out accuracy
- counts of the random control are of the TRUE key; a one-sided 0/1750 has bootstrap CI [0,0] by construction
