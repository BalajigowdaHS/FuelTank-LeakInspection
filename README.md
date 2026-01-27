# Titan Cloud 2026 Intern Technical Assessment

## Overview
You are creating a piece of software that ingests fuel tank inspection and related records in parquet format and uses these to build a predictive failure model for tank leaks. Tank leaks are actually very rare events so I have exagerated their prevalence. You are free to use whatever tooling you desire though I must be able to run the result from a command line. Do not include dodgy packages in the requirements. Expect to take 4 hours, but you are free to spend more.

There are 10 companies, each with inspectors who fill out inspection reports when they visit each station. Each tank should be inspected once per year. While every data element is required, people make mistakes and the inspectors' data entry tools are not robust.

The data supports **recurrent leak events**: a tank may leak multiple times.  When a leak occurs, it is assumed the tank is repaired to a condition equivalent to a new installation.  There is a (potentially very significant) noise element in the tank leaks.

When you are done, provide a link to a personal repo; I won't review anyone's code until the end of the test. I will not run anyone's code until after their presentation, though I will have cloned it. The code must be in Python (shell scripts excepted) and any data you provide must be in parquet format with an accompanying description. Your `Readme.md` must contain instructions on how to run the command(s).  It must be one or more commands, not a Jupyter (or other) notebook.


## Presentation

Please create a slide deck that explains your approach and your findings. For anything you wanted to explore but didn't have the time to, feel free to address that. Please make sure that your presentation is no more than 15 minutes. Less is fine; you do not need to fill the time.

Remember that while the results are important, I am most interested in how you approach the problem as well as how you explain it. This is presumably an unfamiliar domain for you and you are exploring a novel problem. The data is intentionally noisy. The signal may be difficult to tease out of the noise.


## Follow up

During our follow up conversation, I will send you additional inspection records. You will need to predict what tanks will fail in the following four months. (I will also provide another tank leaks file so that you can create metrics.) Alternatively, you can assign every tank a risk of failure as a percentage; in that case please be able to compare those with a greater than 50% failure rate to those tanks that failed.  Whatever metrics you used to report on your modeling should be the same provided as output during the follow up. 

When I run your code to look at the output, I will weight the more recent leaks (those closer to October 2025) than the later ones. There is no formal point system, however; this is a qualitative judgment.


## Extra Credit

Create a prompt for the LLM of your choice that takes handwritten inspection documents and transforms it into a record for insertion (JSON is fine) into the tank inspection table.

Include it in a markdown document in your repo and include several sample documents.

If you choose to do this, I'll also send you one or more handwritten documents in the follow up chat to upload to the LLM if time permits.


## Changes

You are free to follow up with me with questions; I will try to reply quickly. If I find an issue, I may upload a change. Check the repo regularly to pull down any changes. 



## File Inventory

All files are in parquet format in the `data` directory. 

A client has sites (gas stations) and a site has tanks. Inspectors inspect tanks and create tank inspection reports. Enumerations are provided for the relevant columns

### Setup Tables

| File | Description |
|---|---|
| `client_master.parquet` | Fictional gas company clients |
| `site_master.parquet` | Gas station sites |
| `tank_master.parquet` | Tank inventory |
| `inspector_master.parquet` | Inspector roster |


### Inspection Tables
| File | Date Range | Purpose |
|---|---|---|
| `tank_inspection_history.parquet` | ≤ 2025-08-31 | Long-term history |
| `tank_leaks_training.parquet` | ≤ 2025-09-30 | Tank leaks |


### Enum Tables
| File | Description |
|---|---|
| `product_enum.parquet` | Fuel product types |
| `material_enum.parquet` | Tank materials |
| `inspection_result_enum.parquet` | Inspection outcome codes |
| `atg_test_result_enum.parquet` | ATG test result codes |
| `corrosion_severity_enum.parquet` | Corrosion severity scale |

---

## Schemas

### client_master.parquet
| Column | Type | Description |
|---|---|---|
| client_id | int | Primary key |
| company_name | string | Client name |
| company_street | string | HQ street |
| company_city | string | HQ city |
| company_state | string | HQ state |
| company_zip | string | HQ ZIP code |

---

### site_master.parquet
| Column | Type | Description |
|---|---|---|
| site_id | int | Primary key |
| client_id | int | Foreign key to client |
| site_street | string | Address |
| site_city | string | City |
| site_state | string | State |
| site_zip | string | ZIP |
| latitude | float | Latitude |
| longitude | float | Longitude |
---

### tank_master.parquet
| Column | Type | Description |
|---|---|---|
| tank_id | int | Primary key |
| site_id | int | Foreign key to site |
| client_id | int | Foreign key to client |
| product | enum | Diesel / Regular / Premium |
| material | enum | steel / fiberglass / aluminum / composite |
| double_walled | boolean | Double-walled tank |
| has_automatic_tank_gauge | boolean | ATG present |
| install_date | date | Installation date |

---

### tank_inspection.parquet
(All inspection tables share schema)

| Column | Type | Description |
|---|---|---|
| inspection_event_id | string | Unique inspection ID |
| tank_id | int | Tank inspected |
| site_id | int | Site |
| client_id | int | Client |
| inspector_id | string | Inspector UUID |
| inspection_date | date | Inspection date |
| air_temp_f | float | Air temperature |
| ground_temp_f | float | Ground temperature |
| corrosion_severity_code | enum | Corrosion severity |
| atg_test_result_code | enum | ATG test result |
| secondary_containment_compromised | boolean | Containment failure |
| inventory_variance_gpd | float | Inventory variance |
| leak_detection_functional | boolean | Leak detection operational |
| inspection_result_code | enum | Overall result |
| corrective_action_required | boolean | Repair required |

---

### tank_leaks_training.parquet
| Column | Type | Description |
|---|---|---|
| tank_id | int | Tank |
| site_id | int | Site |
| client_id | int | Client |
| leak_date | date | Leak date |



## Some Terms

- Double walled tanks: Some fuel tanks have two walls with an interstitial space armed with a sensor that indicates liquid infiltration. It also helps prevent leakage.
- Secondary containment compromised: Liquid in the tank's interstitial space.
- ATG: Automatic Tank Gauge. Measures parameters in a tank. Sends alerts to a receiver in the station's back office. These are manually placed so they are not foolproof. Just as in real life, not all tanks have ATGs. 
- Inventory variance (GPD): The difference between the inventory expectation (deliveries minus sales) and the ATG reading.



## Tips

- Commit frequently
- Write and include tests
- I prefer `uv` to `pip` for package management. Regardless of how you manage your packages, please be sure to include a `pyproject.toml`.
