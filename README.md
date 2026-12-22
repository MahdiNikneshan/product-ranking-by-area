# Which products to show first in each area

A grocery app sells through hundreds of local vendors, and each delivery area sees one page with 40 products. Which products should be on it, and in which order? This project ranks products by sales and discount, compares simple scores with a trained model, and builds the pages for all areas at once.

**All data is synthetic.** The results show how the methods compare in a simulated market, not what they would earn in a real one.

![How close each ranking gets to the best page](figures/methods.png)

## Approach

1. **Simulate a market:** 60 areas, 600 vendors, 1,500 products and 26 weeks, with weekly discounts and stock. In some categories a discount matters a lot, in others hardly at all.
2. **Score** every product in every area, using only what is known when the week starts: sales, page views, discounts, stock and price.
3. **Build the page** within the shop's rules: at most 5 products per category, and a minimum number of essential, fresh and snack products.
4. **Choose the vendor** in the area that has the product in stock at the highest discount.
5. **Test** on three later weeks that were not used for training or for choosing settings.

The model is XGBoost. It predicts sales per view, not sales, because products at the top of the page sell more simply by being at the top.

## Results

| Ranking | Sales, as % of the best possible page |
|---|---|
| Highest discount | 48% |
| Best sellers, whole country | 57% |
| Sales per view | 74% |
| Best sellers in the area | 77% |
| Sales per view and discount points | 83% |
| Trained model that ignores views | 84% |
| Sales and discount points | 84% |
| **Trained model** | **91%** |

The trained model sold 7.6% more than sales and discount points (95% interval: 6.1% to 9.3%) and was better in 55 of 60 areas. In four other simulated markets its lead was 7% to 10%.

### What I learned

- **Rank per area.** Best sellers in the area reached 77%, against 57% for one list for the whole country.
- **Sales first, discount second.** Points for sales and discount beat either one alone, but the best weight for discount was only 0.05 against 1 for sales. Ranking by discount alone was the worst option.
- **The model needs page views.** Without them it was no better than the simple points in this market, because it learned from what the old page had pushed.
- **Views alone are not enough.** A simple "sales per view" ranking did worse than plain best sellers, because it ignores this week's discounts and is noisy for products that few people see.
- **Fresh pages matter.** With one update per day, 80% of the slots were in stock on average. With an update every 4 hours it was 95%.
- **Build all pages at once.** For 600 areas, one calculation for all areas was about 10 times faster than a loop over areas (0.3 against 3.9 seconds on a laptop), with exactly the same pages.

![Page slots in stock](figures/stock.png)

## Run it

You need Python 3.10 or newer. On a Mac, XGBoost may also need `brew install libomp`.

```bash
make setup      # virtual environment and packages
make run        # full analysis, one to two minutes
make test       # unit tests
make notebook   # re-run the walkthrough notebook
```

Start with [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) for the full story.

## Structure

| Path | Contents |
|---|---|
| `src/product_ranking/simulate.py` | Synthetic areas, vendors, discounts, stock and sales |
| `src/product_ranking/scores.py` | Simple scores and the trained model |
| `src/product_ranking/page.py` | Page rules and vendor choice, as a loop and all at once |
| `src/product_ranking/run.py` | Comparison, stock and speed |
| `tests/` | Unit tests, including a check that no score sees the future |

## Limitations

- A real shop does not know the best possible page. There, the ranking would need an A/B test between areas.
- The simulation assumes that views per slot are known and the same in every area. Real apps must measure them.
- Products do not compete with each other: showing two kinds of milk sells both.
- The ranking looks at sales only. It ignores margin and who pays for the discount.
- Products that were never shown stay hard to judge. The project does not set aside slots to try them.
- How fast products sell out is made up, so the stock numbers only show the direction.

## Stack

Python, NumPy, pandas, XGBoost, matplotlib, pytest
