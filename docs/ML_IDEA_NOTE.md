<!--
File: docs/ML_IDEA_NOTE.md
Role: Early-Stage Machine Learning Idea Note
Description: Concise, plain-language brainstorming note for the M.E. Machine
Learning subject proposing crowd-aware agricultural mandi price forecasting,
paired with verified real-world global and Indian developments.
Dependencies: None (standalone Markdown note grounded in verified web research).
-->

# Idea Note: Crowd-Aware Machine Learning for Farm Market Price Forecasting

**Subject:** Machine Learning (M.E. Semester Note)  
**Author:** Shreyash Arvindbhai Swami  

---

## 1. Where the Idea Started
While looking for an applied **Machine Learning** topic this semester, I noticed a recurring headline in India: tomato and onion farmers sometimes dump their harvest on the road because wholesale market (*mandi*) prices crash overnight, even while a city two districts away is paying high prices.

At first, the ML idea seemed obvious:
> *"Take historical Agmarknet price and arrival data, train a time-series model (like XGBoost or an LSTM), and tell farmers which nearby mandi will pay the highest price next week."*

## 2. The Early Catch (Why Simple ML Isn't Enough)
After reading a bit more into agricultural markets and ML feedback loops, a big catch stood out: **predicting a market price is not like predicting tomorrow's weather**. Weather ignores our forecast, but *farmers react to it*.

If an ML app broadcasts *"Pune Mandi will pay the highest price tomorrow,"* thousands of farmers and truckers could head to Pune at the same time. That sudden flood of trucks will immediately crash Pune's clearing price and leave farmers worse off than before. On top of that, three practical ML headaches quickly showed up in early exploration:
- **Closed Holidays Look Like Crashes:** Public mandi datasets skip holidays, so naively filling blanks with `0` tricks an ML model into predicting fake price crashes.
- **Historical Curves Miss Real-World Shocks:** Past price trends cannot foresee sudden monsoon floods or highway truck strikes.
- **Unfair Quotes:** Dishonest middlemen can post unusually high bait prices that mislead a naive recommender.

## 3. The Refined ML Idea
Instead of building a plain single-market price predictor, the refined idea is a **two-part Machine Learning decision system** for perishable crops:
1. **Network-Aware Price Forecasting:** Treat mandis across India as a connected spatial graph rather than isolated towns. Using a **Spatio-Temporal Graph Neural Network** (combining time trends with neighbor-market attention) and masking closed holiday days, the model can forecast 7-day price risk (`Crash`, `Spike`, or `Stable`) more reliably—and adjust raw confidence scores so alerts aren't overconfident.
2. **Shock-Aware & Crowd-Safe Recommendations:** Pair the ML forecast with a quick live-news check (for floods or strikes), a simple neighbor check to spot outlier prices, and a crowd-balancing step that splits truck suggestions across multiple nearby markets instead of sending everyone to one hub.

This ties cleanly into our **Machine Learning** coursework: time-series modeling, graph learning, probability calibration, and handling feedback shifts when predictions change user behavior.

---

## 4. Similar Developments Around the World

Before locking down the idea, I looked at what governments, tech companies, and researchers are already building in this space:

| Initiative / Platform | Region | What They Are Doing | How Our Idea Differs |
| :--- | :--- | :--- | :--- |
| **eNAM & Agmarknet** | India | Nationwide electronic trading portal linking physical APMC mandis and publishing daily wholesale prices and arrivals. | Provides transparent price discovery and historical feeds, but does not offer crowd-balanced ML routing. |
| **Microsoft FarmBeats** *(Azure Data Manager for Agriculture)* | Global / India | Combines IoT soil sensors, drones, satellite imagery, and weather data with ML for crop yield and sowing advisories. | Focuses mainly on farm-level yield and precision agronomy rather than post-harvest mandi congestion. |
| **IBM Geospatial & Weather AI** | Global | Uses hyper-local weather forecasts and cloud AI to help agribusinesses anticipate supply shocks and crop risks. | Built largely for enterprise agribusinesses rather than daily truck-splitting for smallholder farmers. |
| **CGIAR / IFPRI *GAIA* & Digital Green (*Farmer.Chat*)** | India & Kenya | Uses lightweight, localized mobile AI over chat/voice to deliver grounded farming and market guidance to smallholders. | Great example of accessible delivery, which aligns well with sharing simple routing tips via FPOs or SMS. |
| **World Bank *AgriConnect* & FAO Price Indices** | Global | Supports phone-friendly "small AI" tools for smallholders and tracks macro global food price indices and volatility. | Focuses on macro indices and general market access rather than preventing localized mandi herding crashes. |
| **AgriTech Startups** *(e.g., CropCast AI in India; AgriTech Analytics & Pula in Africa)* | India & Sub-Saharan Africa | Deploy Random Forests, XGBoost, LSTMs, and satellite/weather feeds to predict crop prices and harvest timing. | Mostly treat predicted prices as fixed targets—leaving room to explore **crowd-balanced ML routing** that avoids self-inflicted gluts. |

---

## 5. Early Next Steps
1. Pull a clean sample of daily tomato prices and arrivals from Agmarknet to inspect missing-day patterns and neighbor correlations.
2. Benchmark simple baselines (moving averages, XGBoost) against a small spatial-temporal graph model.
3. Test how splitting recommendations across 3–4 nearby mandis affects simulated farmer earnings compared to chasing a single top price.
