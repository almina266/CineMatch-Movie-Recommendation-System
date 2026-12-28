from feedback_manager import (
    add_rating,
    mark_not_interested,
    get_user_feedback,
    get_not_interested_movies,
    get_user_ratings
)

test_user = 999999

add_rating(test_user, 1, 4.5)
mark_not_interested(test_user, 2)

print("\nUser feedback:")
print(get_user_feedback(test_user))

print("\nNot interested movies:")
print(get_not_interested_movies(test_user))

print("\nUser ratings:")
print(get_user_ratings(test_user))