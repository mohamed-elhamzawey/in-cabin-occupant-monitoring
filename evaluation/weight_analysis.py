import os
import pandas as pd

# ============================================================
# SETTINGS 
# ============================================================

INPUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "oms_output")#set to the folder containing the Excel output files to analyze

OUTPUT_FILE = os.path.join(
    INPUT_FOLDER,
    "Weight_Analysis_Summary.xlsx"
)

SHEET_NAME = "Frame_Log"
WEIGHT_COLUMN = "Weight_kg"
STATE_COLUMN = "Frame_State"

NORMAL_STATE = "Normal"

# Transition filtering settings
IGNORE_FIRST_ENTRIES = 30
IGNORE_BEFORE_ALERT = 5
IGNORE_AFTER_ALERT = 40


# ============================================================
# STATISTICS
# ============================================================

def calculate_statistics(weights):

    weights = pd.to_numeric(
        weights,
        errors="coerce"
    ).dropna()

    n = len(weights)

    if n == 0:
        return {
            "N": 0,
            "Mean": None,
            "Std Dev": None,
            "Min": None,
            "Max": None,
            "Range": None
        }

    return {
        "N": n,
        "Mean": weights.mean(),
        "Std Dev": weights.std(ddof=1) if n > 1 else 0,
        "Min": weights.min(),
        "Max": weights.max(),
        "Range": weights.max() - weights.min()
    }


# ============================================================
# MASK NORMAL DATA AROUND TRANSITIONS
# ============================================================

def create_masked_weights(df):

    # Clean state names
    states = (
        df[STATE_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    normal = NORMAL_STATE.lower()

    # Start by keeping only Normal rows
    keep = states.eq(normal).copy()

    # ========================================================
    # IGNORE FIRST 10 ENTRIES
    # ========================================================

    # Removes the first 10 logged rows from the Masked analysis
    first_end = min(IGNORE_FIRST_ENTRIES, len(df))
    keep.iloc[:first_end] = False


    # ========================================================
    # HANDLE NORMAL <-> ALERT TRANSITIONS
    # ========================================================

    for i in range(1, len(df)):

        previous_state = states.iloc[i - 1]
        current_state = states.iloc[i]

        # ----------------------------------------------------
        # NORMAL -> ALERT
        # Ignore last 2 entries before alert
        # ----------------------------------------------------

        if (
            previous_state == normal
            and current_state != normal
        ):

            start = max(
                0,
                i - IGNORE_BEFORE_ALERT
            )

            keep.iloc[start:i] = False


        # ----------------------------------------------------
        # ALERT -> NORMAL
        # Ignore first 5 entries after returning to Normal
        # ----------------------------------------------------

        elif (
            previous_state != normal
            and current_state == normal
        ):

            end = min(
                len(df),
                i + IGNORE_AFTER_ALERT
            )

            keep.iloc[i:end] = False


    return df.loc[keep, WEIGHT_COLUMN]


# ============================================================
# FIND EXCEL FILES
# ============================================================

excel_files = [
    file
    for file in os.listdir(INPUT_FOLDER)
    if file.lower().endswith(".xlsx")
    and not file.startswith("~$")
    and file != os.path.basename(OUTPUT_FILE)
]

print()
print(f"Found {len(excel_files)} Excel files.")
print()

results = []


# ============================================================
# PROCESS EACH FILE
# ============================================================

for file_name in excel_files:

    file_path = os.path.join(
        INPUT_FOLDER,
        file_name
    )

    print(f"Processing: {file_name}")

    try:

        df = pd.read_excel(
            file_path,
            sheet_name=SHEET_NAME
        )

        # Check columns
        missing_columns = []

        if WEIGHT_COLUMN not in df.columns:
            missing_columns.append(WEIGHT_COLUMN)

        if STATE_COLUMN not in df.columns:
            missing_columns.append(STATE_COLUMN)

        if missing_columns:

            print(
                "  SKIPPED - Missing columns:",
                missing_columns
            )

            continue


        # ====================================================
        # PHASE 1 - ALL WEIGHTS
        # ====================================================

        all_stats = calculate_statistics(
            df[WEIGHT_COLUMN]
        )


        # ====================================================
        # PHASE 2 - MASKED
        #
        # Only stable Normal weights:
        #
        # - Alert rows removed
        # - 2 Normal entries before alert removed
        # - 5 Normal entries after alert removed
        # ====================================================

        masked_weights = create_masked_weights(df)

        masked_stats = calculate_statistics(
            masked_weights
        )


        # ====================================================
        # STORE RESULTS
        # ====================================================

        results.append({

            "File": file_name,

            # ALL
            "All N": all_stats["N"],
            "All Mean": all_stats["Mean"],
            "All Std Dev": all_stats["Std Dev"],
            "All Min": all_stats["Min"],
            "All Max": all_stats["Max"],
            "All Range": all_stats["Range"],

            # MASKED
            "Masked N": masked_stats["N"],
            "Masked Mean": masked_stats["Mean"],
            "Masked Std Dev": masked_stats["Std Dev"],
            "Masked Min": masked_stats["Min"],
            "Masked Max": masked_stats["Max"],
            "Masked Range": masked_stats["Range"]

        })


        print(
            f"  All N: {all_stats['N']} | "
            f"Masked N: {masked_stats['N']}"
        )

        print(
            f"  Masked Range: "
            f"{masked_stats['Range']:.3f}"
            if masked_stats["Range"] is not None
            else "  Masked Range: N/A"
        )

        print()


    except Exception as e:

        print(f"  ERROR: {e}")
        print()


# ============================================================
# CREATE SUMMARY
# ============================================================

if not results:

    print("No valid Excel files were processed.")

else:

    summary_df = pd.DataFrame(results)


    # ========================================================
    # AVERAGE ROW
    # ========================================================

    average_row = {
        "File": "AVERAGE"
    }

    # Do NOT average N.
    # Sum N instead because N represents number of samples.

    average_row["All N"] = summary_df[
        "All N"
    ].sum()

    average_row["Masked N"] = summary_df[
        "Masked N"
    ].sum()


    # Average the actual statistical metrics

    columns_to_average = [

        "All Mean",
        "All Std Dev",
        "All Min",
        "All Max",
        "All Range",

        "Masked Mean",
        "Masked Std Dev",
        "Masked Min",
        "Masked Max",
        "Masked Range"
    ]

    for column in columns_to_average:

        average_row[column] = (
            summary_df[column].mean()
        )


    summary_df = pd.concat(
        [
            summary_df,
            pd.DataFrame([average_row])
        ],
        ignore_index=True
    )


    # ========================================================
    # SAVE EXCEL
    # ========================================================

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        summary_df.to_excel(
            writer,
            sheet_name="Weight_Summary",
            index=False
        )

        worksheet = writer.sheets[
            "Weight_Summary"
        ]


        # Freeze header
        worksheet.freeze_panes = "A2"


        # Auto filter
        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )


        # ====================================================
        # FIX COLUMN WIDTHS
        #
        # Prevents Excel showing #####
        # ====================================================

        for column_cells in worksheet.columns:

            column_letter = (
                column_cells[0].column_letter
            )

            max_length = 0

            for cell in column_cells:

                if cell.value is not None:

                    length = len(
                        str(cell.value)
                    )

                    max_length = max(
                        max_length,
                        length
                    )

            # Give extra space
            worksheet.column_dimensions[
                column_letter
            ].width = min(
                max_length + 4,
                60
            )


        # ====================================================
        # NUMBER FORMATTING
        # ====================================================

        headers = {
            cell.value: cell.column
            for cell in worksheet[1]
        }


        # N columns = INTEGER
        for column_name in [
            "All N",
            "Masked N"
        ]:

            col = headers[column_name]

            for row in range(
                2,
                worksheet.max_row + 1
            ):

                worksheet.cell(
                    row=row,
                    column=col
                ).number_format = "0"


        # Statistical columns = 3 decimal places
        for column_name in columns_to_average:

            col = headers[column_name]

            for row in range(
                2,
                worksheet.max_row + 1
            ):

                worksheet.cell(
                    row=row,
                    column=col
                ).number_format = "0.000"


    # ========================================================
    # DONE
    # ========================================================

    print("=" * 50)

    print("ANALYSIS COMPLETE")

    print("=" * 50)

    print(
        f"\nTransition filtering:\n"
        f"  Normal -> Alert: "
        f"{IGNORE_BEFORE_ALERT} entries removed before alert\n"
        f"  Alert -> Normal: "
        f"{IGNORE_AFTER_ALERT} entries removed after return"
    )

    print(
        f"\nSummary saved to:\n"
        f"{OUTPUT_FILE}"
    )