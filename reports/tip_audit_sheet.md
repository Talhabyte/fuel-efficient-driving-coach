# Tip audit sheet: 20 random test trips

Proposal section 7: *our group checks 20 trips by hand to see if the tips match the data (goal: at least 80% of tips correct)*. For each trip, open it in the dashboard (Upload, then pick the file from `sample_trips/audit/`), look at the speed/RPM chart and the evidence below, and mark each tip **correct** or **wrong** in the CSV.

## Car 154, trip 1298: score 68 (Good)
File: `sample_trips/audit/audit_car154_trip1298.csv`  
Evidence: 2.9 km, 3 min; starts 1 (harsh 0); avg |a| 0.36 m/s²; idle 11% (0 stops > 1 min); >3000 rpm 0 s; speed variation 9.6 km/h

- **Smoother acceleration**: None of your 1 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.36 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 0.6% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 9.6 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 8.4% fuel on this trip.
- **Less idling**: The engine idled for 23 s (11% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.

## Car 199, trip 6469: score 30 (Poor)
File: `sample_trips/audit/audit_car199_trip6469.csv`  
Evidence: 2.4 km, 6 min; starts 3 (harsh 0); avg |a| 0.62 m/s²; idle 40% (1 stops > 1 min); >3000 rpm 2 s; speed variation 10.2 km/h

- **Smoother acceleration**: None of your 3 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.62 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 20.4% fuel on this trip.
- **Less idling**: The engine idled for 2 min (40% of engine time), including 1 stop longer than 1 minute (81 s in total). Switch the engine off at long stops. That could save up to about 8.4% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 10.2 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 20.4% fuel on this trip.

## Car 546, trip 450: score 46 (Average)
File: `sample_trips/audit/audit_car546_trip450.csv`  
Evidence: 7.8 km, 12 min; starts 5 (harsh 2); avg |a| 0.44 m/s²; idle 22% (0 stops > 1 min); >3000 rpm 0 s; speed variation 10.2 km/h

- **Smoother acceleration**: You accelerated harshly in 2 out of 5 starts (above 2 m/s²), and your average acceleration was 0.44 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 10.9% fuel on this trip.
- **Less idling**: The engine idled for 3 min (22% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
- **Steadier speed**: Your speed kept changing: on average it varied by 10.2 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 10.9% fuel on this trip.

## Car 195, trip 1476: score 89 (Excellent)
File: `sample_trips/audit/audit_car195_trip1476.csv`  
Evidence: 2.1 km, 4 min; starts 1 (harsh 0); avg |a| 0.21 m/s²; idle 1% (0 stops > 1 min); >3000 rpm 0 s; speed variation 3.8 km/h

- **(no tips)**: Score was good; no habit was blamed.

## Car 291, trip 1351: score 42 (Poor)
File: `sample_trips/audit/audit_car291_trip1351.csv`  
Evidence: 3.6 km, 4 min; starts 1 (harsh 1); avg |a| 0.54 m/s²; idle 6% (0 stops > 1 min); >3000 rpm 0 s; speed variation 13.1 km/h

- **Smoother acceleration**: You accelerated harshly in 1 out of 1 starts (above 2 m/s²), and your average acceleration was 0.54 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 12.2% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 13.1 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 12.2% fuel on this trip.

## Car 267, trip 715: score 58 (Average)
File: `sample_trips/audit/audit_car267_trip715.csv`  
Evidence: 7.5 km, 12 min; starts 6 (harsh 1); avg |a| 0.43 m/s²; idle 15% (0 stops > 1 min); >3000 rpm 0 s; speed variation 9.9 km/h

- **Smoother acceleration**: You accelerated harshly in 1 out of 6 starts (above 2 m/s²), and your average acceleration was 0.43 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 7.5% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 9.9 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 10.5% fuel on this trip.
- **Less idling**: The engine idled for 2 min (15% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.

## Car 478, trip 2639: score 63 (Good)
File: `sample_trips/audit/audit_car478_trip2639.csv`  
Evidence: 4.6 km, 6 min; starts 2 (harsh 1); avg |a| 0.37 m/s²; idle 17% (0 stops > 1 min); >3000 rpm 0 s; speed variation 10.1 km/h

- **Steadier speed**: Your speed kept changing: on average it varied by 10.1 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 7.1% fuel on this trip.
- **Smoother acceleration**: You accelerated harshly in 1 out of 2 starts (above 2 m/s²), and your average acceleration was 0.37 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 2.1% fuel on this trip.
- **Less idling**: The engine idled for 63 s (17% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.

## Car 478, trip 2788: score 60 (Good)
File: `sample_trips/audit/audit_car478_trip2788.csv`  
Evidence: 4.1 km, 7 min; starts 2 (harsh 0); avg |a| 0.31 m/s²; idle 22% (0 stops > 1 min); >3000 rpm 0 s; speed variation 7.3 km/h

- **Less idling**: The engine idled for 87 s (22% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
- **Steadier speed**: Your speed kept changing: on average it varied by 7.3 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 7.7% fuel on this trip.
- **Smoother acceleration**: None of your 2 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.31 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. On this trip the fuel model sees little direct saving, but this habit lowered your score.

## Car 546, trip 954: score 43 (Poor)
File: `sample_trips/audit/audit_car546_trip954.csv`  
Evidence: 4.1 km, 11 min; starts 8 (harsh 2); avg |a| 0.38 m/s²; idle 31% (1 stops > 1 min); >3000 rpm 0 s; speed variation 7.5 km/h

- **Less idling**: The engine idled for 3 min (31% of engine time), including 1 stop longer than 1 minute (65 s in total). Switch the engine off at long stops. That could save up to about 4.9% fuel on this trip.
- **Smoother acceleration**: You accelerated harshly in 2 out of 8 starts (above 2 m/s²), and your average acceleration was 0.38 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 9.0% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 7.5 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 14.5% fuel on this trip.

## Car 154, trip 2040: score 39 (Poor)
File: `sample_trips/audit/audit_car154_trip2040.csv`  
Evidence: 3.1 km, 8 min; starts 6 (harsh 1); avg |a| 0.51 m/s²; idle 28% (1 stops > 1 min); >3000 rpm 0 s; speed variation 9.0 km/h

- **Less idling**: The engine idled for 2 min (28% of engine time), including 1 stop longer than 1 minute (64 s in total). Switch the engine off at long stops. That could save up to about 4.5% fuel on this trip.
- **Smoother acceleration**: You accelerated harshly in 1 out of 6 starts (above 2 m/s²), and your average acceleration was 0.51 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 20.4% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 9.0 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 21.8% fuel on this trip.

## Car 584, trip 396: score 45 (Poor)
File: `sample_trips/audit/audit_car584_trip396.csv`  
Evidence: 8.0 km, 13 min; starts 7 (harsh 3); avg |a| 0.46 m/s²; idle 23% (0 stops > 1 min); >3000 rpm 0 s; speed variation 10.0 km/h

- **Smoother acceleration**: You accelerated harshly in 3 out of 7 starts (above 2 m/s²), and your average acceleration was 0.46 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 13.6% fuel on this trip.
- **Less idling**: The engine idled for 3 min (23% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
- **Steadier speed**: Your speed kept changing: on average it varied by 10.0 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 15.4% fuel on this trip.

## Car 267, trip 10076: score 58 (Average)
File: `sample_trips/audit/audit_car267_trip10076.csv`  
Evidence: 7.8 km, 12 min; starts 3 (harsh 0); avg |a| 0.42 m/s²; idle 14% (0 stops > 1 min); >3000 rpm 0 s; speed variation 8.5 km/h

- **Smoother acceleration**: None of your 3 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.42 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 8.7% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 8.5 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 14.1% fuel on this trip.
- **Less idling**: The engine idled for 2 min (14% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.

## Car 267, trip 676: score 33 (Poor)
File: `sample_trips/audit/audit_car267_trip676.csv`  
Evidence: 2.3 km, 8 min; starts 10 (harsh 3); avg |a| 0.57 m/s²; idle 52% (0 stops > 1 min); >3000 rpm 0 s; speed variation 8.7 km/h

- **Less idling**: The engine idled for 4 min (52% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
- **Smoother acceleration**: You accelerated harshly in 3 out of 10 starts (above 2 m/s²), and your average acceleration was 0.57 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 6.5% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 8.7 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 6.5% fuel on this trip.

## Car 530, trip 875: score 85 (Excellent)
File: `sample_trips/audit/audit_car530_trip875.csv`  
Evidence: 5.1 km, 4 min; starts 0 (harsh 0); avg |a| 0.30 m/s²; idle 0% (0 stops > 1 min); >3000 rpm 0 s; speed variation 6.4 km/h

- **Steadier speed**: Your speed kept changing: on average it varied by 6.4 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 2.7% fuel on this trip.

## Car 195, trip 1266: score 80 (Excellent)
File: `sample_trips/audit/audit_car195_trip1266.csv`  
Evidence: 4.9 km, 9 min; starts 2 (harsh 0); avg |a| 0.30 m/s²; idle 14% (0 stops > 1 min); >3000 rpm 0 s; speed variation 6.7 km/h

- **Less idling**: The engine idled for 77 s (14% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
- **Steadier speed**: Your speed kept changing: on average it varied by 6.7 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 8.2% fuel on this trip.

## Car 154, trip 1054: score 34 (Poor)
File: `sample_trips/audit/audit_car154_trip1054.csv`  
Evidence: 2.7 km, 4 min; starts 2 (harsh 0); avg |a| 0.60 m/s²; idle 4% (0 stops > 1 min); >3000 rpm 0 s; speed variation 12.0 km/h

- **Smoother acceleration**: None of your 2 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.60 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 16.0% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 12.0 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 21.0% fuel on this trip.

## Car 250, trip 2228: score 36 (Poor)
File: `sample_trips/audit/audit_car250_trip2228.csv`  
Evidence: 3.7 km, 6 min; starts 3 (harsh 0); avg |a| 0.57 m/s²; idle 27% (1 stops > 1 min); >3000 rpm 0 s; speed variation 12.4 km/h

- **Smoother acceleration**: None of your 3 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.57 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 18.5% fuel on this trip.
- **Less idling**: The engine idled for 2 min (27% of engine time), including 1 stop longer than 1 minute (82 s in total). Switch the engine off at long stops. That could save up to about 6.0% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 12.4 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 18.5% fuel on this trip.

## Car 359, trip 2075: score 40 (Poor)
File: `sample_trips/audit/audit_car359_trip2075.csv`  
Evidence: 6.2 km, 15 min; starts 11 (harsh 1); avg |a| 0.50 m/s²; idle 26% (1 stops > 1 min); >3000 rpm 0 s; speed variation 8.6 km/h

- **Smoother acceleration**: You accelerated harshly in 1 out of 11 starts (above 2 m/s²), and your average acceleration was 0.50 m/s². Press the accelerator more gently and brake earlier. Smoother driving could save up to about 10.5% fuel on this trip.
- **Less idling**: The engine idled for 4 min (26% of engine time), including 1 stop longer than 1 minute (2 min in total). Switch the engine off at long stops. That could save up to about 3.9% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 8.6 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 12.1% fuel on this trip.

## Car 250, trip 1866: score 63 (Good)
File: `sample_trips/audit/audit_car250_trip1866.csv`  
Evidence: 4.2 km, 6 min; starts 0 (harsh 0); avg |a| 0.39 m/s²; idle 0% (0 stops > 1 min); >3000 rpm 0 s; speed variation 8.6 km/h

- **Smoother acceleration**: Your average acceleration was 0.39 m/s². Accelerate and brake more gently. Smoother driving could save up to about 9.9% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 8.6 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 18.0% fuel on this trip.

## Car 530, trip 940: score 52 (Average)
File: `sample_trips/audit/audit_car530_trip940.csv`  
Evidence: 1.7 km, 2 min; starts 1 (harsh 0); avg |a| 0.47 m/s²; idle 13% (0 stops > 1 min); >3000 rpm 0 s; speed variation 10.8 km/h

- **Smoother acceleration**: None of your 1 starts was harsh, but you sped up and slowed down a lot: average acceleration 0.47 m/s² (gentle driving is below 0.30). Look further ahead and ease off earlier instead of braking. Smoother driving could save up to about 17.8% fuel on this trip.
- **Steadier speed**: Your speed kept changing: on average it varied by 10.8 km/h within each 30 seconds. Keep a steady speed and a longer gap to the car ahead. A steadier speed could save up to about 23.8% fuel on this trip.
- **Less idling**: The engine idled for 17 s (13% of engine time). No single stop was longer than a minute, so this is mostly traffic; leaving a little earlier or avoiding peak hours would help.
