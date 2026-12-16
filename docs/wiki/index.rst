HyperTagging documentation
==========================

HyperTagging reconstructs particle decay trees from detector final-state
particles using a shared hyperbolic encoder and a level-autoregressive decoder.
This wiki documents the current implementation, its historical compatibility
paths, and the evidence available in this checkout.

Read the :doc:`project_report` for the conclusions, limitations and proposed
experiments. Use the :doc:`pipeline` to reproduce a run and the
:doc:`_generated/status/index` to inspect measurements and download evidence.

.. toctree::
   :maxdepth: 1
   :caption: Results and decisions

   project_report
   _generated/status/index
   study_review
   generic_b_review
   studies
   phase84_85
   previous_studies

.. toctree::
   :maxdepth: 1
   :caption: Physics and implementation

   pipeline
   setup
   dataset
   training
   reconstruction
   evaluation
   architecture
   workflows
   basf2
   _generated/catalog/index

.. toctree::
   :maxdepth: 1
   :caption: Reference and evidence

   _generated/api/index
   _generated/repository/index
   maintaining

Search works with local assets, including when the HTML directory is served
under a local server subpath. No live job polling, remote badges,
fonts, diagrams, or JavaScript services are needed.

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
