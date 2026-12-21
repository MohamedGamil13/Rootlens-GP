# AetherLog Feasibility Pilot Report (RCAEval RE2)

- **Model:** `gemini-3.5-flash-lite` | **Embeddings:** `tfidf` | **Test Cases:** `15`
- **Offline KG:** `18` train cases -> `74` nodes, `111` edges

## Overall Metrics

| Task | Top-1 / Acc | Top-3 | MRR@3 | Macro-P | Macro-R | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Root-Cause Service | 6.7% | 33.3% | 0.200 | 0.053 | 0.053 | 0.053 |
| Fault Type | 13.3% | 46.7% | 0.267 | 0.056 | 0.111 | 0.074 |
| Joint (Service + Fault) | 0.0% | — | — | 0.000 | 0.000 | 0.000 |

## Breakdown by System

| System | N | Service Top-1 | Service Top-3 | Fault Top-1 | Joint Acc | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| re2ob | 5 | 20.0% | 60.0% | 0.0% | 0.0% | 10.18 |
| re2ss | 5 | 0.0% | 40.0% | 20.0% | 0.0% | 11.82 |
| re2tt | 5 | 0.0% | 0.0% | 20.0% | 0.0% | 8.92 |

## Breakdown by Log Feasibility Tier (`feas_cases.csv`)

| Tier | N | Service Top-1 | Service Top-3 | Fault Top-1 | Joint Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B_silent_nothing_flagged | 12 | 0.0% | 25.0% | 16.7% | 0.0% |
| D_root_flagged_among_others | 2 | 50.0% | 100.0% | 0.0% | 0.0% |
| E_root_flagged_alone | 1 | 0.0% | 0.0% | 0.0% | 0.0% |

## Latency & Token Usage

- **Offline KG Construction:** 18 calls, 44803 total tokens (prompt=39457, output=5346), 63.6473s total
- **Online Inference:** 45 calls (10.31s/case avg, 154.60s total)
- **Online Tokens:** 62383 total (4158.9 tokens/case avg; prompt=55767, output=6616)

## Per-Case Predictions

| Case | Tier | GT Service | Pred Service (Top-3) | GT Fault | Pred Fault | Tokens | Latency (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| re2ob_emailservice_disk_3 | B_silent_nothing_flagged | emailservice | paymentservice [MISS] (paymentservice, checkoutservice, redis) | disk | cpu [MISS] | 3089 | 3.94 |
| re2ob_productcatalogservice_loss_2 | D_root_flagged_among_others | productcatalogservice | productcatalogservice [OK] (productcatalogservice, recommendationservice, frontend) | loss | mem [MISS] | 3219 | 16.36 |
| re2ob_checkoutservice_mem_2 | B_silent_nothing_flagged | checkoutservice | paymentservice [TOP3] (paymentservice, checkoutservice, frontend) | mem | socket [MISS] | 3214 | 12.49 |
| re2ob_recommendationservice_delay_3 | B_silent_nothing_flagged | recommendationservice | paymentservice [TOP3] (paymentservice, recommendationservice, frontend) | delay | cpu [MISS] | 3027 | 10.14 |
| re2ob_currencyservice_socket_3 | B_silent_nothing_flagged | currencyservice | paymentservice [MISS] (paymentservice, checkoutservice, emailservice) | socket | delay [MISS] | 2999 | 7.94 |
| re2ss_orders_mem_3 | B_silent_nothing_flagged | orders | queue-master [MISS] (queue-master, carts, front-end) | mem | socket [MISS] | 4376 | 11.39 |
| re2ss_carts_delay_2 | B_silent_nothing_flagged | carts | queue-master [TOP3] (queue-master, carts, carts-db) | delay | socket [MISS] | 4354 | 10.77 |
| re2ss_catalogue_disk_3 | B_silent_nothing_flagged | catalogue | queue-master [MISS] (queue-master, carts, front-end) | disk | socket [MISS] | 4378 | 16.29 |
| re2ss_payment_socket_3 | B_silent_nothing_flagged | payment | queue-master [MISS] (queue-master, carts, user) | socket | socket [OK] | 4451 | 11.43 |
| re2ss_user_loss_3 | D_root_flagged_among_others | user | queue-master [TOP3] (queue-master, user, orders) | loss | socket [MISS] | 4597 | 9.24 |
| re2tt_ts-auth-service_loss_2 | E_root_flagged_alone | ts-auth-service | ts-preserve-other-service [MISS] (ts-preserve-other-service, ts-inside-payment-service, ts-order-service) | loss | delay [MISS] | 4974 | 6.92 |
| re2tt_ts-route-service_mem_3 | B_silent_nothing_flagged | ts-route-service | ts-order-service [MISS] (ts-order-service, ts-inside-payment-service, ts-seat-service) | mem | delay [MISS] | 4985 | 7.42 |
| re2tt_ts-train-service_socket_3 | B_silent_nothing_flagged | ts-train-service | ts-order-service [MISS] (ts-order-service, ts-seat-service, ts-inside-payment-service) | socket | delay [MISS] | 4926 | 10.99 |
| re2tt_ts-order-service_delay_3 | B_silent_nothing_flagged | ts-order-service | ts-inside-payment-service [MISS] (ts-inside-payment-service, ts-station-mongo, ts-route-mongo) | delay | delay [OK] | 4827 | 9.37 |
| re2tt_ts-travel-service_disk_3 | B_silent_nothing_flagged | ts-travel-service | ts-inside-payment-service [MISS] (ts-inside-payment-service, ts-order-service, ts-payment-mongo) | disk | delay [MISS] | 4967 | 9.90 |
