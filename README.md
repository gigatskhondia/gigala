## Gigala (Engineering design by reinforcement learning, genetic algorithms and finite element methods)

Gigala is an open-source AI-native no-data software for intelligent engineering design of physical structures — combining finite element analysis with reinforcement learning and genetic algorithms to produce optimal designs.

Gigala is, to the best of my knowledge, one of the earliest implementations of RL-based topology optimization — with development starting in 2018, predating most academic publications in this space. The framework has since grown into a research platform with clear applications in structural mechanics, offshore engineering, and space construction. 

This research has been cited in Nature Portfolio (2026).

Reinforcement learning brings a fundamentally different approach to topology optimization: global, gradient-free, non-convex, and generalizable — capable of handling stochastic loading and practical engineering constraints. Its sequential nature makes it naturally extensible to manufacturing process planning (agent-technologist) and autonomous assembly of complex structures (agent-builder), including lunar/subsea base construction under dynamic loading.

**Current milestone:** pure DRL is somewhere around 20x20 (effective 40×40 via symmetry); hybrid GA-RL outperforming pure DRL at around 44x44 resolution (effective 88×88 via symmetry exploitation), and has reached a pre-industrial grade where the software can design small elements (like pins, hinges, brackets, etc) on a typical PC. Target applications include autonomous structural assembly for lunar base programs and offshore infrastructure, and complex mechanical systems design.

**Benchmarking** Gigala against SIMP for elastic cantilever beam shows comparable compliance but considerably longer run times. Gigala's advantage lies in non-convex and non-linear problems, where gradient-based methods struggle. In addition, a trained Gigala policy infers almost instantly, which makes transfer learning to new problems practical. Finally, Gigala produces the structure as a sequence of assembly steps, whereas SIMP yields only the final topology.

Modules:
* Topology optimization (structural mechanics)
  * top. optimiz. by RL/GA/FEM
  * autonomous robotic assembly (future feature)
  * plasticity/electroplasticity (future feature)
* Offshore pipelay dynamics → now in [Ocean Intella](https://github.com/gigatskhondia/ocean_intella)
  * dynamics
 
In physically hostile or inaccessible environments—such as subsea infrastructure, Arctic zones, radiation-contaminated sites, and orbital assets—autonomous physical AI is often the only viable way to build and maintain critical systems. Integrating generative structural design (Gigala), high-consequence physics simulation (Ocean Intella), and robotic control (Agent-Builder) creates a closed-loop autonomous engineering workflow for these extreme domains.
 
Design philosophy:
* Open source — fully customizable, no black boxes
* Open access — no license fees, no institutional barriers
* Runs on your laptop — practical performance, low carbon footprint
* Python-native — built for the research community
* AI-first — not bolted on, built in

Cite this work:
* [Reinforcement Learning Guided Engineering Design: from Topology Optimization to Advanced Modelling](https://jngr5.com/index.php/journal-of-next-generation-resea/article/view/95)
* [Practical Topology Optimization with Deep Reinforcement Learning and Genetic Algorithms](https://www.sciencepg.com/article/10.11648/j.ajasr.20261201.11)

→ [Blog](https://gigatskhondia.medium.com/) · [ResearchGate](https://www.researchgate.net/profile/Giorgi-Tskhondia) 

RL agent designing a cantilever:
![Cantilever design by RL](https://github.com/user-attachments/assets/ae471032-56eb-4907-9f0b-e7a7d30038b9)

→ Follow the project: [Gigala](https://gigala.io/)

If Gigala is useful to you:

- ⭐ Star this repo
- [Sponsor](https://www.paypal.me/gigatskhondia) the project
- [Get in touch](https://gigala.io/) — feedback and collaborations welcome
