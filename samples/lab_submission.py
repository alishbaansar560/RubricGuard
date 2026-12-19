# CS-102 Lab 4 - Student Grade Calculator
# Name: Bilal Ahmed


def calculate_average(grades):
    total = 0
    for g in grades:
        total = total + g
    return total / len(grades)


def letter_grade(average):
    if average >= 90:
        return "A"
    elif average >= 80:
        return "B"
    elif average >= 70:
        return "C"
    elif average >= 60:
        return "D"
    else:
        return "F"


def main():
    """Run the grade calculator."""
    grades = []
    while True:
        entry = input("Enter a grade (or 'done'): ")
        if entry == "done":
            break
        grades.append(float(entry))

    avg = calculate_average(grades)
    print(f"Average: {avg:.2f}")
    print("Letter grade:", letter_grade(avg))


if __name__ == "__main__":
    main()
