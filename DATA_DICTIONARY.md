# Data Dictionary

| Column | Type | Meaning | Unit / expected values |
|---|---|---|---|
| `age` | numeric | Age of the used car | years, non-negative |
| `km_driven` | numeric | Total distance driven | kilometres, non-negative |
| `engine` | numeric | Engine displacement | cc, positive |
| `selling_price` | numeric | Selling price (target) | Rs. lakh, positive |

## Sample-data warning
`data/used_cars_sample.csv` contains **synthetic demonstration records**, not observations from CarDekho.

## CarDekho dataset mapping
The Kaggle dataset may use headings such as `year`, `km_driven`, `engine`, and `selling_price`. In that case:
- Convert `year` to `age` using `current_year - year`.
- Remove text units such as `CC` from engine values before numeric conversion.
- Convert `selling_price` to Rs. lakh if it is supplied in rupees: divide by 100000.
- Confirm the dataset's actual column names and units before running the model.
## Data Validation
- Missing values are removed.
- Infinite values are replaced with missing values.
- Age and kilometres driven must be non-negative.
- Engine capacity and selling price must be positive.
- At least five valid records are required.