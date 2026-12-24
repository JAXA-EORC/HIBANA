// Model Name //

HIBANA (Hybrid model integrating fire weather Indices, Burned Area Neural networks, and Anthropogenic fire suppression)

// Release Date //

2026-12-24

// Contents //

00_KBDI_calculator.py
Calculates the Keetch–Byram Drought Index (KBDI) from temperature and rainfall.

00_FDI_VPD_calculator.py
Calculates the VPD-based fire danger index (FDI-VPD).

00_FWI_calculator.py
Calculates the Canadian Fire Weather Index (FWI) and its components.

01_GDP_density_BA.py
Analyzes the relationship between GDP density and observed burned area (BA) fraction by biome.

11-6_NN_pred_fire_regres_LSTM_NoAnonaly_monthly_KBDI_LAI_LC-fraction.py
Preprocesses monthly inputs, classifies biomes, and trains and applies LSTM models to estimate BA.

30_GDP_correction.py
Applies a GDP density based correction to estimated BA using biome specific relationships.

70_BA2emission.py
Estimates fire emissions from BA using biomass, combustion efficiency, and emission factors.

// License and Disclaimer //

This software is distributed under the following MIT License text with the additional terms stated below.

Copyright (c) 2026 Kazuhisa Tanada, Japan Aerospace Exploration Agency (JAXA) / Earth Observation Research Center (EORC)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

// Additional Terms //

When publicly presenting research results obtained using this software or a
modified version of it, including in papers or conference presentations,
users must cite the associated publication.

Associated publication

Hybrid Model of Global Burned Area and Emissions Integrating Fire Weather Indices, LSTM, and Anthropogenic Suppression.
Tanada, K., Murakami, H., Hajima, T., Tachiiri, K., Kawamiya, M., Abe, M., Ogochi, K., and Watanabe, M.,
Journal of Advances in Modeling Earth Systems.,
https://doi.org/10.1029/2026MS006020

Use of this software for purposes contrary to public order or accepted
standards of social conduct is prohibited.

The distributor may revise the terms of use and may discontinue distribution
without prior notice. Revised terms apply to subsequent distributions.
