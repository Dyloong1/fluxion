"""Fluxion on field-scale flood simulations: DikeBreach-Mesh, DikeBreach-Grid and Guadalupe.

Modules
  data      run file format, the per-run tensors the network needs, normalisation statistics, dataset constants
  splits    the train / validation / test run lists
  model     the network (geo-Swin trunk with interleaved face message passing, learned stop, exact level transport)
  rollout   one network step, autoregressive rollout
  metrics   depth metrics and per-split means
  train     the stage trainer (pushforward curriculum or truncated backpropagation through the rollout)
  weights   released weight files
  convert_mswe_gnn, convert_swe_gnn   converters from the public raw data to the run file format
"""
