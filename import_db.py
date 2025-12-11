#!/usr/bin/env python3
"""
Эффективный импорт рецептов из датасета povarenok_recipes_detail напрямую в SQLite базу GoDoor.

Датасет: https://huggingface.co/datasets/d0rj/povarenok_recipes_detail
"""

import sqlite3
import json
import time
import re
from typing import Dict, List, Optional, Any, Iterator
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import os


class GoDoorDBImporter:
    """Класс для эффективного импорта рецептов напрямую в SQLite базу."""

    def __init__(self, db_path: str = "../godoor/godoor.db"):
        """
        Инициализация импортера.

        Args:
            db_path: Путь к SQLite базе данных GoDoor
        """
        self.db_path = os.path.abspath(db_path)
        self.conn = None
        self.cursor = None

        # Кэши для ID
        self.admin_user_id = None
        self.default_space_id = None

        print(f"База данных: {self.db_path}")

    def connect(self):
        """Подключиться к базе данных."""
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()

        # Отключаем foreign key checks для скорости
        self.cursor.execute("PRAGMA foreign_keys = OFF")
        self.cursor.execute("PRAGMA synchronous = OFF")
        self.cursor.execute("PRAGMA journal_mode = MEMORY")
        self.cursor.execute("PRAGMA cache_size = 100000")

        print("✓ Подключено к базе данных")

    def disconnect(self):
        """Отключиться от базы данных."""
        if self.conn:
            # Включаем foreign key checks обратно
            self.cursor.execute("PRAGMA foreign_keys = ON")
            self.conn.commit()
            self.conn.close()
            print("✓ Отключено от базы данных")

    def get_admin_user_id(self) -> int:
        """Получить ID админа."""
        if self.admin_user_id is None:
            self.cursor.execute("SELECT id FROM users WHERE username = 'admin' LIMIT 1")
            result = self.cursor.fetchone()
            if result:
                self.admin_user_id = result[0]
            else:
                raise Exception("Пользователь admin не найден")
        return self.admin_user_id

    def get_default_space_id(self) -> int:
        """Получить ID активного пространства пользователя."""
        if self.default_space_id is None:
            # Получить активное пространство пользователя admin
            self.cursor.execute("""
                SELECT s.id FROM spaces s
                JOIN user_spaces us ON s.id = us.space_id
                JOIN users u ON us.user_id = u.id
                WHERE u.username = 'admin' AND us.active = 1
                ORDER BY us.created_at ASC
                LIMIT 1
            """)
            result = self.cursor.fetchone()
            if result:
                self.default_space_id = result[0]
            else:
                # Fallback: взять первое пространство с именем Default
                self.cursor.execute("SELECT id FROM spaces WHERE name = 'Default' ORDER BY id ASC LIMIT 1")
                result = self.cursor.fetchone()
                if result:
                    self.default_space_id = result[0]
                else:
                    raise Exception("Пространство 'Default' не найдено")
        return self.default_space_id

    def clean_text(self, text: str) -> str:
        """Очистить текст от лишних символов."""
        if not isinstance(text, str) or not text:
            return ""
        # Убираем лишние пробелы и переносы строк
        return re.sub(r'\s+', ' ', text.strip())

    def parse_time_to_minutes(self, time_str: str) -> int:
        """Парсить строку времени в минуты."""
        if not time_str or not isinstance(time_str, str):
            return 30

        time_str = time_str.lower().strip()

        # Ищем числа в строке
        numbers = re.findall(r'\d+', time_str)

        if not numbers:
            return 30

        # Берем первое число
        minutes = int(numbers[0])

        # Если есть "час" или "hour", умножаем на 60
        if any(word in time_str for word in ['час', 'hour', 'ч', 'h', 'часов', 'hours']):
            minutes *= 60

        return max(1, min(minutes, 1440))  # Ограничиваем от 1 мин до 24 часов

    def parse_portions_count(self, portions_str: str) -> int:
        """Парсить количество порций."""
        if not portions_str or not isinstance(portions_str, str):
            return 4

        # Ищем первое число
        numbers = re.findall(r'\d+', portions_str)
        if numbers:
            portions = int(numbers[0])
            return max(1, min(portions, 50))  # Ограничиваем разумными пределами

        return 4

    def parse_ingredients(self, ingredients_data: List[Dict]) -> List[Dict]:
        """Парсить ингредиенты из датасета."""
        parsed = []

        for ing in ingredients_data:
            if not isinstance(ing, dict):
                continue

            name = self.clean_text(ing.get('name', ''))
            if not name:
                continue

            count = ing.get('count')
            amount = ""
            unit = ""

            count_str = ""
            if count and count != 'null':
                count_str = str(count).strip()
                if count_str:
                    # Простой парсинг количества и единицы измерения
                    parts = count_str.split()
                    if parts:
                        amount = parts[0]
                        if len(parts) > 1:
                            unit = ' '.join(parts[1:])

            ingredient = {
                'name': name,
                'unit': unit,
                'original_count': count_str if count_str else ""
            }

            # Добавляем amount только если он не пустой
            if amount.strip():
                ingredient['amount'] = amount

            parsed.append(ingredient)

        return parsed

    def assign_ingredients_to_steps(self, ingredients: List[Dict], steps: List[Dict]) -> List[Dict]:
        """Распределить ингредиенты по шагам на основе текста инструкции."""
        if not steps:
            return steps

        # Создаем копию шагов
        updated_steps = []
        for step in steps:
            updated_step = step.copy()
            updated_step['ingredients'] = []
            updated_steps.append(updated_step)

        # Для каждого ингредиента ищем шаг, где он упоминается
        assigned_ingredients = set()

        for ing in ingredients:
            ing_name = ing['name'].lower().strip()
            assigned = False

            # Ищем шаг, где упоминается этот ингредиент
            for step in updated_steps:
                step_text = step['instruction'].lower()

                # Разбиваем название ингредиента на слова для более гибкого поиска
                ing_words = set(ing_name.split())

                # Проверяем, содержится ли название ингредиента целиком
                if ing_name in step_text:
                    step['ingredients'].append(ing)
                    assigned_ingredients.add(ing['name'])
                    assigned = True
                    break

                # Проверяем, содержатся ли ключевые слова ингредиента
                # (минимум 2 слова должны совпадать для избежания ложных срабатываний)
                step_words = set(step_text.split())
                common_words = ing_words.intersection(step_words)

                if len(common_words) >= 2 or (len(ing_words) == 1 and common_words):
                    step['ingredients'].append(ing)
                    assigned_ingredients.add(ing['name'])
                    assigned = True
                    break

            # Если не нашли подходящий шаг, добавляем в первый шаг
            if not assigned:
                updated_steps[0]['ingredients'].append(ing)
                assigned_ingredients.add(ing['name'])

        # Сортируем ингредиенты в каждом шаге по порядку
        for step in updated_steps:
            step['ingredients'].sort(key=lambda x: x.get('order', 0))
        for step in updated_steps:
            if step['ingredients']:
                import json
                ingredients_json = json.dumps(step['ingredients'], ensure_ascii=False)
                step['instruction'] = f"<!-- INGREDIENTS: {ingredients_json} -->\n{step['instruction']}"

        return updated_steps

    def prepare_steps_data(self, steps: List[str], images: List[str] = None, ingredients: List[Dict] = None) -> List[Dict]:
        """Подготовить данные шагов."""
        if not steps:
            return [{
                'name': 'Приготовление',
                'instruction': 'Инструкция не указана',
                'order': 1,
                'ingredients': ingredients or []
            }]

        prepared_steps = []

        for i, step in enumerate(steps, 1):
            step_text = self.clean_text(step)
            if not step_text:
                continue

            instruction_parts = []

            # Добавляем изображение если есть
            if images and i-1 < len(images) and images[i-1]:
                image_url = images[i-1]
                if isinstance(image_url, str) and image_url.startswith('http'):
                    instruction_parts.append(f"![Шаг {i}]({image_url})")
                    instruction_parts.append("")

            instruction_parts.append(step_text)
            base_instruction = '\n'.join(instruction_parts)

            prepared_steps.append({
                'name': f'Шаг {i}',
                'instruction': base_instruction,
                'order': i,
                'ingredients': []
            })

        # Распределяем ингредиенты по шагам
        if ingredients:
            prepared_steps = self.assign_ingredients_to_steps(ingredients, prepared_steps)

        return prepared_steps if prepared_steps else [{
            'name': 'Приготовление',
            'instruction': 'Инструкция не указана',
            'order': 1,
            'ingredients': ingredients or []
        }]

    def prepare_recipe_data(self, recipe_dict: Dict) -> Optional[Dict]:
        """Подготовить данные рецепта для вставки."""
        try:
            title = self.clean_text(recipe_dict.get('title', ''))
            if not title or len(title) < 3:
                return None

            description = self.clean_text(recipe_dict.get('description', ''))
            if len(description) > 5000:  # Ограничиваем длину описания
                description = description[:4997] + "..."

            # Время приготовления
            cooking_time = self.parse_time_to_minutes(recipe_dict.get('cooking_time', '30 минут'))

            # Количество порций
            portions_count = self.parse_portions_count(recipe_dict.get('portions_count', '4'))

            # Парсим ингредиенты
            ingredients_data = recipe_dict.get('ingredients', [])
            ingredients = self.parse_ingredients(ingredients_data)

            # Создаем шаги
            cooking_steps = recipe_dict.get('cooking_steps', [])
            step_images = recipe_dict.get('cooking_steps_images_urls', [])
            steps = self.prepare_steps_data(cooking_steps, step_images, ingredients)

            # Изображение рецепта
            main_image_url = recipe_dict.get('main_image_url', '')
            image = None
            if main_image_url and isinstance(main_image_url, str) and main_image_url.startswith('http'):
                image = main_image_url

            # Категории/ключевые слова из поля kroshki
            categories = recipe_dict.get('kroshki', [])
            if isinstance(categories, str):
                # Если категории переданы как строка, попробуем распарсить
                try:
                    import json
                    categories = json.loads(categories)
                except:
                    categories = [categories]
            elif not isinstance(categories, list):
                categories = []

            # Очищаем и фильтруем категории
            keywords = []
            for cat in categories:
                if isinstance(cat, str):
                    cat_clean = self.clean_text(cat)
                    if cat_clean and len(cat_clean) > 1:
                        keywords.append(cat_clean)

            return {
                'name': title,
                'description': description if description else None,
                'image': image,
                'servings': portions_count,
                'servings_text': '',
                'working_time': cooking_time,
                'waiting_time': 0,
                'internal': False,
                'private': False,
                'created_by_id': self.get_admin_user_id(),
                'space_id': self.get_default_space_id(),
                'rating': None,
                'steps': steps,
                'keywords': keywords  # Добавляем ключевые слова
            }

        except Exception as e:
            print(f"Ошибка обработки рецепта: {e}")
            return None

    def insert_recipes_batch(self, recipes_data: List[Dict]) -> int:
        """Вставить рецепты пачкой."""
        if not recipes_data:
            return 0

        try:
            # Начинаем транзакцию
            self.conn.execute("BEGIN TRANSACTION")

            recipe_ids = []
            step_ids = []

            # Собираем все уникальные foods, units и keywords
            all_food_names = set()
            all_unit_names = set()
            all_keyword_names = set()

            for recipe in recipes_data:
                # Собираем keywords
                for keyword in recipe.get('keywords', []):
                    all_keyword_names.add(keyword)

                for step in recipe['steps']:
                    for ing in step['ingredients']:
                        all_food_names.add(ing['name'])
                        if ing.get('unit'):
                            all_unit_names.add(ing['unit'])

            # Создаем foods записи
            food_name_to_id = {}
            if all_food_names:
                food_insert_sql = """
                INSERT OR IGNORE INTO foods (
                    name, description, space_id, created_at, updated_at
                ) VALUES (?, '', ?, datetime('now'), datetime('now'))
                """

                for food_name in all_food_names:
                    self.cursor.execute(food_insert_sql, (food_name, self.get_default_space_id()))

                # Получаем ID созданных foods
                food_select_sql = "SELECT id, name FROM foods WHERE name IN ({})".format(
                    ','.join(['?'] * len(all_food_names))
                )
                self.cursor.execute(food_select_sql, list(all_food_names))
                for row in self.cursor.fetchall():
                    food_name_to_id[row[1]] = row[0]

            # Создаем units записи
            unit_name_to_id = {}
            if all_unit_names:
                unit_insert_sql = """
                INSERT OR IGNORE INTO units (
                    name, description, space_id, created_at, updated_at
                ) VALUES (?, '', ?, datetime('now'), datetime('now'))
                """

                for unit_name in all_unit_names:
                    self.cursor.execute(unit_insert_sql, (unit_name, self.get_default_space_id()))

                # Получаем ID созданных units
                unit_select_sql = "SELECT id, name FROM units WHERE name IN ({})".format(
                    ','.join(['?'] * len(all_unit_names))
                )
                self.cursor.execute(unit_select_sql, list(all_unit_names))
                for row in self.cursor.fetchall():
                    unit_name_to_id[row[1]] = row[0]

            # Создаем keywords записи
            keyword_name_to_id = {}
            if all_keyword_names:
                keyword_insert_sql = """
                INSERT OR IGNORE INTO keywords (
                    name, description, space_id, created_at, updated_at
                ) VALUES (?, '', ?, datetime('now'), datetime('now'))
                """

                for keyword_name in all_keyword_names:
                    self.cursor.execute(keyword_insert_sql, (keyword_name, self.get_default_space_id()))

                # Получаем ID созданных keywords
                keyword_select_sql = "SELECT id, name FROM keywords WHERE name IN ({})".format(
                    ','.join(['?'] * len(all_keyword_names))
                )
                self.cursor.execute(keyword_select_sql, list(all_keyword_names))
                for row in self.cursor.fetchall():
                    keyword_name_to_id[row[1]] = row[0]

            # Вставляем рецепты
            recipe_insert_sql = """
            INSERT INTO recipes (
                name, description, image, servings, servings_text,
                working_time, waiting_time, internal, private,
                created_by_id, space_id, rating, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """

            for recipe in recipes_data:
                self.cursor.execute(recipe_insert_sql, (
                    recipe['name'],
                    recipe['description'],
                    recipe['image'],
                    recipe['servings'],
                    recipe['servings_text'],
                    recipe['working_time'],
                    recipe['waiting_time'],
                    recipe['internal'],
                    recipe['private'],
                    recipe['created_by_id'],
                    recipe['space_id'],
                    recipe['rating']
                ))
                recipe_ids.append(self.cursor.lastrowid)

            # Вставляем шаги и сохраняем их ID
            step_insert_sql = """
            INSERT INTO steps (
                name, instruction, time, "order", show_as_header, show_ingredients_table,
                space_id, recipe_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """

            ingredient_insert_sql = """
            INSERT INTO ingredients (
                food_id, unit_id, amount, note, is_header, no_amount, "order",
                space_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """

            step_ingredients_insert_sql = """
            INSERT INTO step_ingredients (step_id, ingredient_id) VALUES (?, ?)
            """

            for recipe, recipe_id in zip(recipes_data, recipe_ids):
                for step_data in recipe['steps']:
                    # Вставляем шаг
                    self.cursor.execute(step_insert_sql, (
                        step_data['name'],
                        step_data['instruction'],
                        step_data.get('time', 0),
                        step_data['order'],
                        True,  # show_as_header
                        True,  # show_ingredients_table
                        recipe['space_id'],
                        recipe_id
                    ))
                    step_id = self.cursor.lastrowid
                    step_ids.append(step_id)

                    # Вставляем ингредиенты для этого шага
                    for i, ing in enumerate(step_data['ingredients']):
                        food_id = food_name_to_id.get(ing['name'])
                        unit_id = unit_name_to_id.get(ing.get('unit')) if ing.get('unit') else None

                        amount = 0.0
                        if 'amount' in ing and ing['amount']:
                            try:
                                amount = float(ing['amount'])
                            except (ValueError, TypeError):
                                amount = 0.0

                        note = ing.get('original_count', '')

                        # Вставляем ингредиент
                        self.cursor.execute(ingredient_insert_sql, (
                            food_id,
                            unit_id,
                            amount,
                            note,
                            False,  # is_header
                            False,  # no_amount
                            i,      # order
                            recipe['space_id']
                        ))
                        ingredient_id = self.cursor.lastrowid

                        # Создаем связь между шагом и ингредиентом
                        self.cursor.execute(step_ingredients_insert_sql, (step_id, ingredient_id))

            # Создаем связи между рецептами и keywords
            recipe_keywords_insert_sql = """
            INSERT OR IGNORE INTO recipe_keywords (recipe_id, keyword_id) VALUES (?, ?)
            """

            for recipe, recipe_id in zip(recipes_data, recipe_ids):
                for keyword_name in recipe.get('keywords', []):
                    if keyword_name in keyword_name_to_id:
                        keyword_id = keyword_name_to_id[keyword_name]
                        self.cursor.execute(recipe_keywords_insert_sql, (recipe_id, keyword_id))

            # Коммитим транзакцию
            self.conn.commit()

            return len(recipes_data)

        except Exception as e:
            self.conn.rollback()
            print(f"Ошибка вставки пачки: {e}")
            import traceback
            traceback.print_exc()
            return 0

    def import_recipes(self, limit: int = None, batch_size: int = 1000):
        """Импортировать рецепты."""
        print("Начинаем импорт рецептов напрямую в базу данных...")
        print(f"Batch size: {batch_size}")

        start_time = time.time()

        # Подключаемся к БД
        self.connect()

        try:
            # Скачиваем датасет
            print("Скачиваем датасет...")
            dataset = load_dataset("d0rj/povarenok_recipes_detail", split="train")

            # Конвертируем в pandas для удобства
            df = pd.DataFrame(dataset)

            # Ограничиваем если нужно
            if limit:
                df = df.head(limit)
                print(f"Ограничено до {limit} рецептов")

            total_recipes = len(df)
            print(f"Всего рецептов для обработки: {total_recipes}")

            # Обрабатываем рецепты пачками
            imported_count = 0
            failed_count = 0

            with tqdm(total=total_recipes, desc="Импорт рецептов") as pbar:
                batch = []

                for _, row in df.iterrows():
                    recipe_data = self.prepare_recipe_data(row.to_dict())

                    if recipe_data:
                        batch.append(recipe_data)

                        # Когда пачка заполнена, вставляем
                        if len(batch) >= batch_size:
                            inserted = self.insert_recipes_batch(batch)
                            imported_count += inserted
                            if inserted < len(batch):
                                failed_count += len(batch) - inserted

                            batch = []
                            pbar.update(len(batch) + inserted)
                            pbar.set_postfix({
                                'imported': imported_count,
                                'failed': failed_count
                            })
                    else:
                        failed_count += 1
                        pbar.update(1)

                # Вставляем остатки
                if batch:
                    inserted = self.insert_recipes_batch(batch)
                    imported_count += inserted
                    if inserted < len(batch):
                        failed_count += len(batch) - inserted

                    pbar.update(len(batch))

            print("\n✓ Импорт завершен!")
            print(f"  Импортировано: {imported_count}")
            print(f"  Пропущено/ошибок: {failed_count}")
            print(f"  Время: {time.time() - start_time:.1f} сек")

        finally:
            self.disconnect()


def main():
    """Основная функция."""
    import argparse

    parser = argparse.ArgumentParser(description='Импорт рецептов напрямую в базу GoDoor')
    parser.add_argument('--db', default='../godoor/godoor.db',
                       help='Путь к базе данных SQLite (по умолчанию: ../godoor/godoor.db)')
    parser.add_argument('--limit', type=int, help='Ограничить количество импортируемых рецептов')
    parser.add_argument('--batch-size', type=int, default=1000,
                       help='Размер пачки для вставки (по умолчанию: 1000)')

    args = parser.parse_args()

    try:
        importer = GoDoorDBImporter(args.db)
        importer.import_recipes(args.limit, args.batch_size)

    except KeyboardInterrupt:
        print("\nИмпорт прерван пользователем")
    except Exception as e:
        print(f"Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()