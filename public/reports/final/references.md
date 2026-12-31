# References

<!--
Format (APA-like, author-year): one list item per entry, sorted by first author's surname.
  - [key] Surname, A. B., Other, C., & Last, D. (YYYY). Title. *Venue*, volume(issue), pages. URL
Cite in the sections as [@key] -> (Surname et al., YYYY) or @key -> Surname et al. (YYYY).
build_report.py prefers these entries over references.bib (same keys in both files) and warns
about unknown keys and entries never cited.
Rule: only works cited in sections/*.md (37 entries, checked 2026-11-21), only real, verifiable
works; a detail that could not be confirmed (some page ranges, the tutorial's date) is left out
rather than guessed.
Verified 2026-11-23: feng2020 date from the tutorial page ("Created On: Dec 17, 2020") and the first
commit of pytorch/tutorials intermediate_source/mario_rl_tutorial.py (PR #1281, 2020-12-18 UTC);
kirk2023 pages/DOI from the JAIR article page (jair.org/index.php/jair/article/view/14174) and the
PDF header ("JAIR 76 (2023) 201-264, published 01/2023"); arXiv id from arxiv.org/abs/2111.09794. Check every author list, year and venue against the original before
submission. If a later section (results, discussion) cites a new work, add it here AND in
references.bib with the same key.
-->

- [agarwal2021] Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. In *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*.
- [amodei2016] Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., & Mané, D. (2016). Concrete problems in AI safety. arXiv:1606.06565
- [bellemare2013] Bellemare, M. G., Naddaf, Y., Veness, J., & Bowling, M. (2013). The Arcade Learning Environment: An evaluation platform for general agents. *Journal of Artificial Intelligence Research*, 47, 253–279.
- [bellman1957] Bellman, R. (1957). *Dynamic programming*. Princeton University Press.
- [burda2019] Burda, Y., Edwards, H., Pathak, D., Storkey, A., Darrell, T., & Efros, A. A. (2019). Large-scale study of curiosity-driven learning. In *International Conference on Learning Representations (ICLR)*.
- [cobbe2020] Cobbe, K., Hesse, C., Hilton, J., & Schulman, J. (2020). Leveraging procedural generation to benchmark reinforcement learning. In *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119.
- [cobbe2019] Cobbe, K., Klimov, O., Hesse, C., Kim, T., & Schulman, J. (2019). Quantifying generalization in reinforcement learning. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97.
- [engstrom2020] Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., & Madry, A. (2020). Implementation matters in deep policy gradients: A case study on PPO and TRPO. In *International Conference on Learning Representations (ICLR)*.
- [feng2020] Feng, Y., Subramanian, S., Wang, H., & Guo, S. (2020, December 17). Train a Mario-playing RL agent. *PyTorch Tutorials*. Retrieved November 19, 2026, from https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
- [vanhasselt2010] van Hasselt, H. (2010). Double Q-learning. In *Advances in Neural Information Processing Systems 23 (NIPS 2010)*.
- [vanhasselt2016] van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. In *Proceedings of the Thirtieth AAAI Conference on Artificial Intelligence (AAAI-16)*. arXiv:1509.06461
- [henderson2018] Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. In *Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence (AAAI-18)*.
- [huang2022] Huang, S., Dossa, R. F. J., Raffin, A., Kanervisto, A., & Wang, W. (2022). The 37 implementation details of Proximal Policy Optimization. *ICLR Blog Track*. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- [kaelbling1998] Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). Planning and acting in partially observable stochastic domains. *Artificial Intelligence*, 101(1–2), 99–134.
- [karakovskiy2012] Karakovskiy, S., & Togelius, J. (2012). The Mario AI benchmark and competitions. *IEEE Transactions on Computational Intelligence and AI in Games*, 4(1), 55–67.
- [kauten2018] Kauten, C. (2018). *Super Mario Bros for OpenAI Gym* (gym-super-mario-bros; version 9.1.0 used, with nes-py 9.0.1) [Computer software]. https://github.com/Kautenja/gym-super-mario-bros
- [kingma2015] Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*.
- [kirk2023] Kirk, R., Zhang, A., Grefenstette, E., & Rocktäschel, T. (2023). A survey of zero-shot generalisation in deep reinforcement learning. *Journal of Artificial Intelligence Research*, 76, 201–264. https://doi.org/10.1613/jair.1.14174 (arXiv:2111.09794)
- [lin1992] Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8(3–4), 293–321.
- [machado2018] Machado, M. C., Bellemare, M. G., Talvitie, E., Veness, J., Hausknecht, M., & Bowling, M. (2018). Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for general agents. *Journal of Artificial Intelligence Research*, 61, 523–562.
- [mnih2016] Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). Asynchronous methods for deep reinforcement learning. In *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, PMLR 48.
- [mnih2015] Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
- [ng1999] Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. In *Proceedings of the Sixteenth International Conference on Machine Learning (ICML)*.
- [pathak2017] Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017). Curiosity-driven exploration by self-supervised prediction. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70.
- [puterman1994] Puterman, M. L. (1994). *Markov decision processes: Discrete stochastic dynamic programming*. John Wiley & Sons.
- [raffin2021] Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1–8.
- [raffin2020] Raffin, A. (2020). *RL Baselines3 Zoo* [Computer software]. https://github.com/DLR-RM/rl-baselines3-zoo
- [schulman2015] Schulman, J., Levine, S., Moritz, P., Jordan, M., & Abbeel, P. (2015). Trust region policy optimization. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37.
- [schulman2016] Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In *International Conference on Learning Representations (ICLR)*. arXiv:1506.02438
- [schulman2017] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347
- [sutton2018] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
- [sutton2000] Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (2000). Policy gradient methods for reinforcement learning with function approximation. In *Advances in Neural Information Processing Systems 12 (NIPS 1999)*.
- [togelius2010] Togelius, J., Karakovskiy, S., & Baumgarten, R. (2010). The 2009 Mario AI competition. In *IEEE Congress on Evolutionary Computation (CEC)*.
- [towers2024] Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2024). Gymnasium: A standard interface for reinforcement learning environments. arXiv:2407.17032
- [watkins1992] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- [williams1992] Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
- [zhang2018] Zhang, C., Vinyals, O., Munos, R., & Bengio, S. (2018). A study on overfitting in deep reinforcement learning. arXiv:1804.06893
- [ross2011] Ross, S., Gordon, G., & Bagnell, D. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. In *Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR 15, 627–635.
- [pomerleau1989] Pomerleau, D. A. (1989). ALVINN: An autonomous land vehicle in a neural network. In *Advances in Neural Information Processing Systems 1 (NIPS 1988)*, 305–313.
- [ng2000] Ng, A. Y., & Russell, S. (2000). Algorithms for inverse reinforcement learning. In *Proceedings of the Seventeenth International Conference on Machine Learning (ICML)*, 663–670.
<!-- Added 2026-11-24 at the end of the list (to keep merges with baruh/videos-docs easy; the build sorts).
Verified: ross2011 at proceedings.mlr.press/v15/ross11a.html (title, authors, AISTATS 2011, PMLR 15, pp. 627-635);
pomerleau1989 at proceedings.neurips.cc (NIPS 1, 1988 conference, published 1989) and the CMU RI record (pp. 305-313);
ng2000 at dblp conf/icml/NgR00 (ICML 2000, pp. 663-670). -->
- [vanhasselt2016popart] van Hasselt, H., Guez, A., Hessel, M., Mnih, V., & Silver, D. (2016). Learning values across many orders of magnitude. In *Advances in Neural Information Processing Systems 29 (NIPS 2016)*. arXiv:1602.07714
- [vietnh2020] vietnh1009. (n.d.). *Super-mario-bros-PPO-pytorch* [Computer software; trained networks, one per level, 7 buttons]. Retrieved December 8, 2026, from https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch
<!-- Added 2026-11-27 (PopArt, cited in 06 for novelty B; the course's L10 "Adaptive target normalization" slide
cites it). Not the same paper as [vanhasselt2016] (Double DQN, AAAI-16). Authors, title and venue as given in the
stage-6 report; check against the NeurIPS proceedings page before submission. -->
- [bardes2022] Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-invariance-covariance regularization for self-supervised learning. In *International Conference on Learning Representations (ICLR)*.
- [ha2018] Ha, D., & Schmidhuber, J. (2018). World models. *arXiv preprint arXiv:1803.10122*.
- [schwarzer2021] Schwarzer, M., Anand, A., Goel, R., Hjelm, R. D., Courville, A., & Bachman, P. (2021). Data-efficient reinforcement learning with self-predictive representations. In *International Conference on Learning Representations (ICLR)*.
- [wang2016] Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. (2016). Dueling network architectures for deep reinforcement learning. In *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, PMLR 48, 1995–2003.
- [sutton2011] Sutton, R. S., Modayil, J., Delp, M., Degris, T., Pilarski, P. M., White, A., & Precup, D. (2011). Horde: A scalable real-time architecture for learning knowledge from unsupervised sensorimotor interaction. In *Proceedings of the 10th International Conference on Autonomous Agents and Multiagent Systems (AAMAS)*, 761–768.
- [juozapaitis2019] Juozapaitis, Z., Koul, A., Fern, A., Erwig, M., & Doshi-Velez, F. (2019). Explainable reinforcement learning via reward decomposition. In *IJCAI/ECAI Workshop on Explainable Artificial Intelligence*.
- [takehi2026] Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). Sparks of weight-space programming: LLMs can natively read & write neural network weights. Blog post, MIT CSAIL, November 2, 2026. https://rikiyat.github.io/blog/weight-space-programming
<!-- Added 2026-12-14. Authors, title and address as cited by arXiv:2611.37841 [62] and arXiv:2611.18553; date from arXiv:2611.09382 [5]. -->
